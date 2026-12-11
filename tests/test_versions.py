"""Версионность уроков и операции над метками.

Версия — не номер, а дата: у урока остаются created_at и updated_at, а каждая
правка кладёт прошлое состояние в историю с датой замены. Эти тесты держат
именно такое поведение.
"""
from __future__ import annotations

import pytest

from onesmcp_memory.service import MemoryService
from onesmcp_memory.store import Store
from tests.conftest import FakeClient

LESSON = {
    "title": "Ошибка проведения документа",
    "lesson": "Проверять заполнение склада до проведения",
    "situation": "Документ не проводится",
    "action": "Открыл реквизиты",
    "outcome": "Склад был пуст",
    "tags": ["1С", "проведение"],
}


async def test_update_archives_previous_version(service: MemoryService):
    created = await service.add_lesson(**LESSON)
    original = service.get_lesson(created["id"])

    result = await service.update_lesson(created["id"], title="Новый заголовок")

    assert result["updated"] is True
    assert result["revisions"] == 1
    history = service.revisions(created["id"])
    assert history["total"] == 1
    old = history["revisions"][0]
    assert old["title"] == original["title"]
    assert old["lesson"] == original["lesson"]
    assert old["created_at"] == original["created_at"]
    assert old["archived_at"] >= old["updated_at"]


async def test_unchanged_update_does_not_create_version(
    service: MemoryService, fake_client: FakeClient
):
    created = await service.add_lesson(**LESSON)
    calls = len(fake_client.encode_calls)

    result = await service.update_lesson(
        created["id"],
        title=LESSON["title"],
        lesson=LESSON["lesson"],
        situation=LESSON["situation"],
        action=LESSON["action"],
        outcome=LESSON["outcome"],
        tags=LESSON["tags"],
    )

    assert result["updated"] is False
    assert result["unchanged"] is True
    assert result["revisions"] == 0
    assert len(fake_client.encode_calls) == calls
    assert service.revisions(created["id"])["total"] == 0


async def test_each_edit_adds_dated_version(service: MemoryService):
    created = await service.add_lesson(**LESSON)

    await service.update_lesson(created["id"], lesson="Первая правка")
    await service.update_lesson(created["id"], lesson="Вторая правка")

    history = service.revisions(created["id"])["revisions"]
    assert len(history) == 2
    # Свежая версия сверху: в ней уже первая правка.
    assert history[0]["lesson"] == "Первая правка"
    assert history[1]["lesson"] == LESSON["lesson"]
    assert history[0]["archived_at"] >= history[1]["archived_at"]


async def test_include_history_in_get(service: MemoryService):
    created = await service.add_lesson(**LESSON)
    await service.update_lesson(created["id"], outcome="Склад заполнен")

    payload = service.get_lesson(created["id"], include_history=True)

    assert payload["outcome"] == "Склад заполнен"
    assert payload["revisions"][0]["outcome"] == "Склад был пуст"


async def test_delete_removes_history(service: MemoryService):
    created = await service.add_lesson(**LESSON)
    await service.update_lesson(created["id"], title="Другой")

    service.delete_lesson(created["id"])

    assert service.store.revision_count() == 0


async def test_rename_tag_rewrites_lessons_and_keeps_versions(
    service: MemoryService, fake_client: FakeClient
):
    first = await service.add_lesson(**LESSON)
    second = await service.add_lesson(
        title="Проведение в другой базе",
        lesson="Тот же склад",
        tags=["1С", "склад"],
    )
    calls = len(fake_client.encode_calls)

    result = await service.rename_tag("1с", "1С:ERP")

    assert result["affected"] == 2
    assert result["mode"] == "dense+sparse+colbert"
    assert "1С:ERP" in service.get_lesson(first["id"])["tags"]
    assert "1С:ERP" in service.get_lesson(second["id"])["tags"]
    assert len(fake_client.encode_calls) > calls
    # Пересчёт векторов — это правка урока, история должна её видеть.
    assert service.revisions(first["id"])["total"] == 1
    assert service.revisions(second["id"])["total"] == 1


async def test_rename_missing_tag(service: MemoryService):
    with pytest.raises(ValueError, match="не найдена"):
        await service.rename_tag("нет-такой", "новая")


async def test_delete_tag(service: MemoryService):
    created = await service.add_lesson(**LESSON)

    result = await service.delete_tag("1С")

    assert result["affected"] == 1
    assert service.get_lesson(created["id"])["tags"] == ["проведение"]


async def test_tag_counts_are_case_insensitive(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(
        title="Второй урок",
        lesson="Ещё вывод",
        tags=["1с", "Проведение", "склад"],
    )

    tags = {item["name"].casefold(): item["count"] for item in service.tags()["tags"]}

    assert tags["1с"] == 2
    assert tags["проведение"] == 2
    assert tags["склад"] == 1


async def test_list_query_filters_text(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(title="Кофеварка", lesson="Перерыв перенесли")

    found = service.list_lessons(query="склад")
    missing = service.list_lessons(query="кофеварка")

    assert found["total"] == 1
    assert found["lessons"][0]["title"] == LESSON["title"]
    assert missing["total"] == 1
    assert missing["lessons"][0]["title"] == "Кофеварка"


async def test_list_query_escapes_like_wildcards(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(title="Проценты", lesson="Скидка 100% на склад")

    found = service.list_lessons(query="100%")

    assert found["total"] == 1
    assert found["lessons"][0]["title"] == "Проценты"


async def test_tags_filter_is_case_insensitive(service: MemoryService):
    await service.add_lesson(**LESSON)

    found = service.list_lessons(tags=["1с"])

    assert found["total"] == 1


async def test_export_import_roundtrip(service: MemoryService):
    await service.add_lesson(**LESSON)
    exported = service.export_lessons()
    assert exported["format"] == "onesmcp-memory/lessons"
    assert len(exported["lessons"]) == 1

    imported = await service.import_lessons(exported["lessons"])
    assert imported["added"] == 0
    assert imported["duplicates"] == 1
    assert imported["errors"] == []


async def test_import_reports_bad_items(service: MemoryService):
    result = await service.import_lessons(
        [
            {"title": "Хороший", "lesson": "Вывод"},
            {"title": " ", "lesson": "Без заголовка"},
            "не объект",
        ]
    )

    assert result["added"] == 1
    assert len(result["errors"]) == 2
    assert "title" in result["errors"][0]["error"]


async def test_stats_include_versions_and_dates(service: MemoryService):
    created = await service.add_lesson(**LESSON)
    await service.update_lesson(created["id"], title="Правка")

    stats = service.stats()

    assert stats["revisions"] == 1
    assert stats["tags"] == 2
    assert stats["oldest_created_at"] is not None
    assert stats["newest_created_at"] is not None
    assert stats["avg_colbert_tokens"] > 0


async def test_embeddings_status_reports_capabilities(service: MemoryService):
    status = await service.embeddings_status()

    assert status["reachable"] is True
    assert status["capabilities"] == ["dense", "sparse", "colbert"]
    assert status["latency_ms"] >= 0
    # Поля боевого /stats, а не выдуманные имена: панель показывает модель.
    assert status["model"] == "fake"
    assert status["device"] == "cpu"
    assert status["rerank"] is True


def test_store_revisions_are_dated_and_ordered(settings):
    store = Store(settings.db_path)
    try:
        from tests.conftest import vector_for

        first = store.add(
            __import__("onesmcp_memory.models", fromlist=["LessonInput"]).LessonInput(
                title="Первый", lesson="Вывод"
            ),
            vector_for("Первый Вывод"),
            "hash-1",
        )
        store.update(
            first,
            __import__("onesmcp_memory.models", fromlist=["LessonInput"]).LessonInput(
                title="Второй", lesson="Вывод"
            ),
            vector_for("Второй Вывод"),
            "hash-2",
        )

        history = store.revisions(first)

        assert len(history) == 1
        assert history[0]["title"] == "Первый"
        assert history[0]["archived_at"]
        assert store.revision_count() == 1
    finally:
        store.close()
