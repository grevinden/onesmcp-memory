"""Служба памяти: CRUD, поиск, деградация и проверки полей."""
from __future__ import annotations

import pytest

from onesmcp_memory.config import Settings
from onesmcp_memory.service import MemoryService
from onesmcp_memory.vectors import EmbeddingsError
from tests.conftest import FakeClient

LESSON = {
    "title": "Ошибка проведения документа",
    "lesson": "Проверять заполнение склада до проведения",
    "situation": "Документ не проводится",
    "action": "Открыл реквизиты",
    "outcome": "Склад был пуст",
    "tags": ["1С", "проведение"],
    "source": "test",
}


async def test_add_and_get(service: MemoryService):
    result = await service.add_lesson(**LESSON)

    assert result["duplicate"] is False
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
    assert second["id"] == first["id"]
    assert len(fake_client.encode_calls) == 1
    assert service.store.count() == 1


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
    assert stats["db_bytes"] > 0
