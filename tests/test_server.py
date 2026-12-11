"""MCP-обёртка: имена инструментов, их вызовы и /health."""
from __future__ import annotations

import httpx
import pytest
from mcp.server.mcpserver.exceptions import ToolError

from onesmcp_memory.config import Settings
from onesmcp_memory.server import INSTRUCTIONS, build_server
from onesmcp_memory.service import MemoryService


@pytest.fixture
def built(settings: Settings, fake_client):
    service = MemoryService(settings, client=fake_client)
    server, _same = build_server(settings, service=service)
    yield server, service
    service.store.close()


async def test_tools_are_registered(built):
    server, _service = built

    tools = {tool.name: tool for tool in await server.list_tools()}
    assert set(tools) == {
        "memory_add_lesson",
        "memory_search",
        "memory_get_lesson",
        "memory_update_lesson",
        "memory_delete_lesson",
        "memory_list_lessons",
        "memory_tags",
        "memory_stats",
        "memory_history",
    }
    assert "секрет" in tools["memory_add_lesson"].description.lower()
    assert server.instructions == INSTRUCTIONS


def test_instructions_teach_self_learning_and_errors():
    text = INSTRUCTIONS.casefold()
    # Агент сохраняет уроки сам, исправляет их и сообщает об ошибках.
    assert "сам" in text
    assert "memory_add_lesson" in text
    assert "memory_update_lesson" in text
    assert "degraded" in text
    assert "скажи" in text or "сообщай" in text
    assert "истори" in text


def test_instructions_do_not_crown_a_version():
    text = INSTRUCTIONS.casefold()
    # Ни одна версия не «главная»: ревизия — маркер хранения, а выбор за агентом.
    assert "не главная" in text
    assert "не «текущая»" in text
    assert "не бери первую автоматически" in text
    assert "сравни" in text


async def test_history_tool_reports_dated_versions(built):
    server, _service = built

    added = await server.call_tool(
        "memory_add_lesson",
        {"title": "Первый", "lesson": "Вывод"},
    )
    lesson_id = added.structured_content["id"]
    await server.call_tool(
        "memory_update_lesson", {"id": lesson_id, "title": "Второй"}
    )

    history = await server.call_tool("memory_history", {"id": lesson_id})
    payload = history.structured_content
    assert payload["total"] == 1
    assert payload["revisions"][0]["title"] == "Первый"
    assert payload["revisions"][0]["archived_at"]

    fetched = await server.call_tool(
        "memory_get_lesson", {"id": lesson_id, "include_history": True}
    )
    assert fetched.structured_content["title"] == "Второй"
    assert fetched.structured_content["revisions"][0]["title"] == "Первый"

    revision_id = payload["revisions"][0]["id"]
    assert payload["revisions"][0]["revision"] == revision_id
    old = await server.call_tool(
        "memory_get_lesson", {"id": lesson_id, "revision": revision_id}
    )
    assert old.structured_content["title"] == "Первый"
    # Прочитанная версия называет себя так же, как в выдаче поиска.
    assert old.structured_content["revision"] == revision_id


async def test_list_compact_and_tags_tools(built):
    server, _service = built

    await server.call_tool(
        "memory_add_lesson",
        {"title": "Первый", "lesson": "Вывод", "tags": ["1С", "склад"]},
    )

    listed = await server.call_tool(
        "memory_list_lessons", {"limit": 5, "compact": True}
    )
    row = listed.structured_content["lessons"][0]
    assert set(row) == {"id", "title", "tags", "created_at", "updated_at"}
    assert "lesson" not in row

    tags = await server.call_tool("memory_tags", {})
    assert tags.structured_content["total"] == 2
    assert {item["name"] for item in tags.structured_content["tags"]} == {
        "1С",
        "склад",
    }


async def test_add_search_get_delete_through_tools(built):
    server, _service = built

    added = await server.call_tool(
        "memory_add_lesson",
        {
            "title": "Ошибка проведения документа",
            "lesson": "Проверять заполнение склада до проведения",
            "situation": "Документ не проводится",
            "action": "Открыл реквизиты",
            "outcome": "Склад был пуст",
            "tags": ["1С"],
        },
    )
    lesson_id = added.structured_content["id"]

    found = await server.call_tool(
        "memory_search", {"query": "проведение документа", "limit": 3}
    )
    result = found.structured_content
    item = result["results"][0]
    assert item["lesson_id"] == lesson_id
    assert result["mode"] == "dense+sparse+colbert+rerank"
    # Агенту — урок с вложенными версиями и оценками, без текста.
    assert "lesson" not in item
    assert "current" not in item["versions"][0]
    assert item["versions"][0]["revision"] is None
    assert item["versions"][0]["scores"]["rerank"] is not None
    assert item["versions"][0]["ranks"]["rerank"] == 1

    fetched = await server.call_tool("memory_get_lesson", {"id": lesson_id})
    assert fetched.structured_content["title"] == "Ошибка проведения документа"

    listed = await server.call_tool("memory_list_lessons", {"limit": 5})
    assert listed.structured_content["total"] == 1

    stats = await server.call_tool("memory_stats", {})
    assert stats.structured_content["lessons"] == 1

    deleted = await server.call_tool("memory_delete_lesson", {"id": lesson_id})
    assert deleted.structured_content["deleted"] is True


async def test_tool_validation_error_is_visible(built):
    server, _service = built

    with pytest.raises(Exception) as caught:
        await server.call_tool("memory_add_lesson", {"title": " ", "lesson": "вывод"})
    # Причина не теряется: клиент видит, какое поле не так.
    assert "title" in str(caught.value.__cause__)


async def test_expected_errors_reach_the_model(built):
    server, _service = built

    with pytest.raises(ToolError, match="1…50"):
        await server.call_tool("memory_list_lessons", {"limit": 100})
    with pytest.raises(ToolError, match="не найден"):
        await server.call_tool("memory_get_lesson", {"id": 999})


async def test_search_description_teaches_query_wording(built):
    server, _service = built

    tools = {tool.name: tool for tool in await server.list_tools()}
    text = tools["memory_search"].description.casefold()
    assert "в начало" in text
    assert "одна тема" in text
    assert "порог" in text


async def test_health_route(built):
    server, _service = built
    app = server.streamable_http_app()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://memory") as client:
        response = await client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["service"] == "onesmcp-memory"
    assert body["lessons"] == 0
