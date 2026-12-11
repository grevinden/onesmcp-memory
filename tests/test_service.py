"""Служба памяти: CRUD, поиск, деградация и проверки полей."""
from __future__ import annotations

import pytest

from onesmcp_memory.config import Settings
from onesmcp_memory.service import MemoryService, _embed_hash, _lesson_input
from onesmcp_memory.vectors import EmbeddingsError
from tests.conftest import FakeClient

LESSON = {
    "title": "Ошибка проведения документа",
    "lesson": "Проверять заполнение склада до проведения",
    "situation": "Документ не проводится",
    "action": "Открыл реквизиты",
    "outcome": "Склад был пуст",
    "tags": ["1С", "проведение"],
}


async def test_add_and_get(service: MemoryService):
    result = await service.add_lesson(**LESSON)

    assert result["duplicate"] is False
    assert result["created"] is True
    assert result["mode"] == "dense+sparse+colbert"
    assert result["representations"] == ["dense", "sparse", "colbert"]
    assert result["colbert_tokens"] > 0

    lesson = service.get_lesson(result["id"])
    assert lesson["title"] == LESSON["title"]
    assert lesson["tags"] == ["1С", "проведение"]


async def test_duplicate_is_reported(service: MemoryService, fake_client: FakeClient):
    first = await service.add_lesson(**LESSON)
    second = await service.add_lesson(**LESSON)

    assert second["duplicate"] is True
    assert second["created"] is False
    assert second["id"] == first["id"]
    assert len(fake_client.encode_calls) == 1
    assert service.store.count() == 1


async def test_stale_hash_finds_same_content(
    service: MemoryService, fake_client: FakeClient
):
    """Хеш от прежней версии текста не должен рождать второй урок.

    ``embed_hash`` считается по тексту, который уходил в модель. Текст менялся
    между версиями (например, со ссылками), поэтому у старых записей хеш может
    не совпадать с текущим. Содержимое при этом то же — и второй записи быть
    не должно.
    """
    first = await service.add_lesson(**LESSON)
    service.store.set_embed_hash(first["id"], "хеш-из-прежней-версии")

    second = await service.add_lesson(**LESSON)

    assert second["duplicate"] is True
    assert second["created"] is False
    assert second["id"] == first["id"]
    assert len(fake_client.encode_calls) == 1
    assert service.store.count() == 1
    expected = _embed_hash(_lesson_input(**LESSON))
    assert service.store.find_by_hash(expected).id == first["id"]


async def test_update_replaces_fields(service: MemoryService):
    created = await service.add_lesson(**LESSON)
    before = service.get_lesson(created["id"])

    result = await service.update_lesson(created["id"], title="Новый заголовок")
    after = service.get_lesson(created["id"])

    assert result["updated"] is True
    assert after["title"] == "Новый заголовок"
    assert after["lesson"] == LESSON["lesson"]
    assert after["created_at"] == before["created_at"]


async def test_update_unknown_lesson(service: MemoryService):
    with pytest.raises(ValueError, match="не найден"):
        await service.update_lesson(999, title="Нет")


async def test_delete(service: MemoryService):
    created = await service.add_lesson(**LESSON)

    assert service.delete_lesson(created["id"])["deleted"] is True
    with pytest.raises(ValueError, match="не найден"):
        service.get_lesson(created["id"])
    with pytest.raises(ValueError, match="не найден"):
        service.delete_lesson(created["id"])


async def test_search_uses_all_representations(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(
        title="Кофеварка",
        lesson="Перерыв перенесли на час",
        tags=["офис"],
    )

    result = await service.search("ошибка проведения документа")

    assert result["mode"] == "dense+sparse+colbert+rerank"
    assert result["degraded"] == []
    assert result["total_lessons"] == 2
    assert result["results"][0]["title"] == LESSON["title"]
    scores = result["results"][0]["scores"]
    assert scores["dense"] is not None
    assert scores["sparse"] is not None
    assert scores["colbert"] is not None
    assert scores["rerank"] is not None
    assert result["results"][0]["ranks"]["colbert"] == 1


async def test_search_without_colbert_reports_degradation(
    settings: Settings, fake_client: FakeClient
):
    fake_client.colbert = False
    service = MemoryService(settings, client=fake_client)
    try:
        await service.add_lesson(**LESSON)
        result = await service.search("проведение документа")
    finally:
        service.store.close()

    assert result["mode"] == "dense+sparse+rerank"
    assert any(item.startswith("colbert:") for item in result["degraded"])
    assert result["results"][0]["scores"]["colbert"] is None


async def test_search_without_rerank_reports_degradation(
    settings: Settings, fake_client: FakeClient
):
    fake_client.rerank_available = False
    service = MemoryService(settings, client=fake_client)
    try:
        await service.add_lesson(**LESSON)
        result = await service.search("проведение документа")
    finally:
        service.store.close()

    assert result["mode"] == "dense+sparse+colbert"
    assert any(item.startswith("rerank:") for item in result["degraded"])
    assert result["results"][0]["scores"]["rerank"] is None


async def test_search_respects_tags(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(
        title="Другое", lesson="Вывод", tags=["заметки"]
    )

    result = await service.search("проведение", tags=["1С"])
    assert len(result["results"]) == 1
    assert result["results"][0]["title"] == LESSON["title"]


async def test_search_empty_memory(service: MemoryService):
    result = await service.search("что угодно")

    assert result["results"] == []
    assert result["total_lessons"] == 0
    assert result["candidates"] == 0


async def test_search_empty_by_tags_names_the_reason(service: MemoryService):
    await service.add_lesson(**LESSON)

    result = await service.search("проведение", tags=["нет-такой"])

    assert result["results"] == []
    assert result["below_threshold"] == 0
    assert result["filtered"] == 0
    assert result["min_rerank"] == 0.02
    assert "меток" in result["hint"]
    assert "memory_tags" in result["hint"]


async def test_list_lessons(service: MemoryService):
    await service.add_lesson(**LESSON)
    await service.add_lesson(title="Второй", lesson="Вывод")

    listed = service.list_lessons(limit=1)
    assert len(listed["lessons"]) == 1
    assert listed["total"] == 2
    assert listed["all_lessons"] == 2
    tagged = service.list_lessons(limit=10, tags=["1С"])
    assert tagged["total"] == 1
    assert tagged["all_lessons"] == 2
    assert len(tagged["lessons"]) == 1


async def test_list_lessons_compact_has_no_bodies(service: MemoryService):
    await service.add_lesson(**LESSON)

    listed = service.list_lessons(limit=5, compact=True)
    row = listed["lessons"][0]

    assert set(row) == {"id", "title", "tags", "created_at", "updated_at"}
    assert "lesson" not in row
    assert row["title"] == LESSON["title"]
    assert listed["total"] == 1


async def test_validation(service: MemoryService):
    with pytest.raises(ValueError, match="title"):
        await service.add_lesson(title="  ", lesson="Вывод")
    with pytest.raises(ValueError, match="lesson"):
        await service.add_lesson(title="Заголовок", lesson="")
    with pytest.raises(ValueError, match="limit"):
        await service.search("запрос", limit=0)
    with pytest.raises(ValueError, match="limit"):
        await service.search("запрос", limit=51)
    with pytest.raises(ValueError, match="offset"):
        service.list_lessons(offset=-1)


async def test_encode_failure_is_explained(settings: Settings):
    class BrokenClient(FakeClient):
        async def encode(self, texts, *, max_length=None):
            raise EmbeddingsError("служба расчёта недоступна")

    service = MemoryService(settings, client=BrokenClient())
    try:
        with pytest.raises(ValueError, match="служба расчёта"):
            await service.add_lesson(**LESSON)
    finally:
        service.store.close()


async def test_stats(service: MemoryService):
    await service.add_lesson(**LESSON)

    stats = service.stats()
    assert stats["lessons"] == 1
    assert stats["representations"] == {
        "lessons": 1,
        "dense": 1,
        "sparse": 1,
        "colbert": 1,
    }
    assert stats["colbert_max_tokens"] == 64
    assert stats["min_rerank"] == 0.02
    assert stats["db_bytes"] > 0


async def test_search_compact_returns_lesson_with_versions(service: MemoryService):
    created = await service.add_lesson(**LESSON)

    result = await service.search("ошибка проведения документа", compact=True)
    item = result["results"][0]

    # Корень — урок, версии вложены; ни одна версия не объявлена главной.
    assert item["lesson_id"] == created["id"]
    assert set(item) == {"lesson_id", "versions"}
    version = item["versions"][0]
    assert version["revision"] is None
    assert "current" not in version
    assert version["title"] == LESSON["title"]
    assert version["tags"] == ["1С", "проведение"]
    assert "lesson" not in version
    assert "situation" not in version
    assert version["scores"]["rerank"] is not None
    assert version["scores"]["lexical"] == 1.0
    assert version["scores"]["rrf"] > 0
    assert version["ranks"]["dense"] == 1
    assert version["ranks"]["rerank"] == 1


async def test_search_compact_returns_all_versions_in_rerank_order(
    settings: Settings, fake_client: FakeClient
):
    class VersionRerankClient(FakeClient):
        async def rerank(self, query, candidates):
            self.rerank_calls.append((query, list(candidates)))
            return [
                1.0 if "старая" in text.casefold() else 0.5
                for _identifier, text in candidates
            ], None

    service = MemoryService(settings, client=VersionRerankClient())
    try:
        created = await service.add_lesson(
            title="Версия старая", lesson="Проверка версий"
        )
        await service.update_lesson(created["id"], title="Версия новая")
        result = await service.search("версия", compact=True)
        item = result["results"][0]
        versions = item["versions"]
        old = versions[0]
        fetched = service.get_lesson(created["id"], revision=old["revision"])
    finally:
        service.store.close()

    # Все версии урока — вложенный список; порядок задал реранкер.
    assert item["lesson_id"] == created["id"]
    assert len(versions) == 2
    assert old["revision"] is not None
    assert old["title"] == "Версия старая"
    assert old["scores"]["rerank"] == 1.0
    assert old["ranks"]["rerank"] == 1
    assert versions[1]["scores"]["rerank"] == 0.5
    assert versions[1]["ranks"]["rerank"] == 2
    assert old["scores"]["dense"] is not None
    assert old["scores"]["sparse"] is not None
    assert old["scores"]["colbert"] is not None
    assert old["scores"]["lexical"] == 1.0
    assert old["scores"]["rrf"] > 0
    assert old["ranks"]["dense"] is not None
    assert "lesson" not in old
    assert "current" not in old
    assert fetched["title"] == "Версия старая"


async def test_search_filters_versions_by_scores_and_ranks(
    settings: Settings, fake_client: FakeClient
):
    class VersionRerankClient(FakeClient):
        async def rerank(self, query, candidates):
            self.rerank_calls.append((query, list(candidates)))
            return [
                1.0 if "старая" in text.casefold() else 0.5
                for _identifier, text in candidates
            ], None

    service = MemoryService(settings, client=VersionRerankClient())
    try:
        created = await service.add_lesson(
            title="Версия старая", lesson="Проверка версий"
        )
        await service.update_lesson(created["id"], title="Версия новая")

        by_score = await service.search(
            "версия", compact=True, min_scores={"rerank": 0.9}
        )
        by_rank = await service.search(
            "версия", compact=True, max_ranks={"rerank": 1}
        )
        nothing = await service.search(
            "версия", compact=True, min_scores={"rerank": 1.5}
        )
    finally:
        service.store.close()

    # Фильтры оставляют только те версии, которые в них попадают.
    kept = by_score["results"][0]["versions"]
    assert [item["revision"] is not None for item in kept] == [True]
    assert by_rank["results"][0]["versions"] == kept
    assert by_rank["filtered"] == 1
    assert nothing["results"] == []
    assert nothing["filtered"] == 2
    assert "фильтры" in nothing["hint"].casefold()


async def test_search_rejects_unknown_filters(service: MemoryService):
    with pytest.raises(ValueError, match="min_scores"):
        await service.search("версия", min_scores={"similarity": 0.5})
    with pytest.raises(ValueError, match="max_ranks"):
        await service.search("версия", max_ranks={"rrf": 1})
    with pytest.raises(ValueError, match="начинается"):
        await service.search("версия", max_ranks={"rerank": 0})


async def test_get_unknown_revision(service: MemoryService):
    created = await service.add_lesson(**LESSON)

    with pytest.raises(ValueError, match="не найдена"):
        service.get_lesson(created["id"], revision=999999)


async def test_search_below_threshold_returns_empty_with_hint(service: MemoryService):
    await service.add_lesson(**LESSON)

    result = await service.search("как приготовить борщ")

    assert result["results"] == []
    assert result["min_rerank"] == 0.02
    assert result["below_threshold"] == 1
    assert "порог" in result["hint"].casefold()


async def test_exact_token_survives_threshold_and_sorts_first(
    settings: Settings, fake_client: FakeClient
):
    class ExactLowRerankClient(FakeClient):
        async def rerank(self, query, candidates):
            scores = [
                0.01 if "sqlpwd" in text.casefold() else 0.5
                for _identifier, text in candidates
            ]
            return scores, None

    service = MemoryService(settings, client=ExactLowRerankClient())
    try:
        exact = await service.add_lesson(
            title="Пароль автономного сервера",
            lesson="Передавать через sqlpwd.txt",
        )
        other = await service.add_lesson(title="Другое", lesson="Обычный урок")
        result = await service.search("sqlpwd")
        compact = await service.search("sqlpwd", compact=True)
        strict = await service.search(
            "sqlpwd", compact=True, min_scores={"rerank": 0.2}
        )
    finally:
        service.store.close()

    first = result["results"][0]
    assert first["id"] == exact["id"]
    assert first["exact_match"] is True
    assert first["scores"]["rerank"] == 0.01

    groups = {item["lesson_id"]: item["versions"] for item in compact["results"]}
    assert groups[exact["id"]][0]["ranks"]["lexical"] == 1
    # Урок без слов запроса не получает место в канале точных слов.
    assert groups[other["id"]][0]["ranks"]["lexical"] is None

    # Фильтр модели строгий: exact_match не обходит нижнюю границу.
    assert [item["lesson_id"] for item in strict["results"]] == [other["id"]]
    assert strict["filtered"] >= 1


async def test_duplicate_requires_every_field_including_links(service: MemoryService):
    """Дубликат — только полное совпадение: ссылка входит в текст урока."""
    first = await service.add_lesson(
        title="Автономный сервер",
        lesson="Пароль передаётся из файла.",
        tags=["1С", "ibsrv"],
        links=[{"url": "https://example.com/doc", "description": "Документация"}],
    )

    without_link = await service.add_lesson(
        title="Автономный сервер",
        lesson="Пароль передаётся из файла.",
        tags=["1С", "ibsrv"],
    )
    copy = await service.add_lesson(
        title="Автономный сервер",
        lesson="Пароль передаётся из файла.",
        tags=["1С", "ibsrv"],
        links=[{"url": "https://example.com/doc", "description": "Документация"}],
    )

    assert without_link["duplicate"] is False
    assert without_link["id"] != first["id"]
    # Сосед по заголовку и выводу виден сразу: возможно, это правка, не новый урок.
    assert without_link["similar_to"] == first["id"]
    assert copy["duplicate"] is True
    assert copy["id"] == first["id"]
    assert "similar_to" not in copy

    other = await service.add_lesson(title="Другое", lesson="О другом")
    assert "similar_to" not in other
