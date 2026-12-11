"""Живая проверка MCP-транспорта: инструменты по HTTP, а не в процессе.

Нужна запущенная служба памяти и живая служба расчёта за ней. Скрипт
подключается как настоящий MCP-клиент, перечисляет инструменты и вызывает их.

Запуск::

    uv run python scripts/verify_mcp.py --url http://127.0.0.1:49510/mcp

Код возврата 1 — проверка не прошла.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

import httpx
from mcp.client import Client

from onesmcp_memory import __version__

EXPECTED_TOOLS = {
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


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:49510/mcp")
    parser.add_argument("--health", default="http://127.0.0.1:49510/health")
    args = parser.parse_args()

    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("ok   " if condition else "FAIL ") + message)
        if not condition:
            failures.append(message)

    async with httpx.AsyncClient() as http:
        health_response = await http.get(args.health, timeout=10)
    health_response.raise_for_status()
    health = health_response.json()
    check(health.get("status") == "ok", f"/health: {health.get('status')}")
    check(
        health.get("version") == __version__,
        f"версия службы: {health.get('version')}",
    )

    async with Client(args.url, read_timeout_seconds=600) as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        check(names == EXPECTED_TOOLS, f"инструменты: {sorted(names)}")
        check(
            "секрет" in (client.instructions or "").lower(),
            "инструкция предупреждает не сохранять секреты",
        )

        added = await client.call_tool(
            "memory_add_lesson",
            {
                "title": "Живая проверка MCP",
                "lesson": "Инструменты памяти вызываются по HTTP, а не в процессе.",
                "situation": "Проверяем транспорт.",
                "action": "Подключились как MCP-клиент.",
                "outcome": "Инструмент ответил.",
                "tags": ["проверка"],
                "links": [
                    {
                        "url": "https://modelcontextprotocol.io",
                        "description": "Документация MCP",
                    }
                ],
            },
        )
        payload = added.structured_content
        check(payload["duplicate"] is False, f"урок добавлен, id {payload['id']}")
        lesson_id = payload["id"]

        found = await client.call_tool(
            "memory_search", {"query": "вызов инструментов по HTTP", "limit": 3}
        )
        result = found.structured_content
        check(
            result["mode"].endswith("+rerank"),
            f"поиск: режим {result['mode']}, деградации {result['degraded']}",
        )
        group = next(
            (
                item
                for item in result["results"]
                if item["lesson_id"] == lesson_id
            ),
            None,
        )
        check(group is not None, "поиск нашёл добавленный урок")
        if group is not None:
            versions = group["versions"]
            check(set(group) == {"lesson_id", "versions"}, "корень — урок, версии вложены")
            check(bool(versions), f"версий в выдаче: {len(versions)}")
            check(
                "lesson" not in versions[0] and "current" not in versions[0],
                "текста и главной версии в выдаче нет",
            )
            check(
                versions[0]["scores"].get("rerank") is not None
                and versions[0]["ranks"].get("rerank") == 1,
                "первая версия — по реранкеру",
            )

        fetched = await client.call_tool("memory_get_lesson", {"id": lesson_id})
        check(
            fetched.structured_content.get("links")
            == [
                {
                    "url": "https://modelcontextprotocol.io",
                    "description": "Документация MCP",
                }
            ],
            "ссылки читаются через memory_get_lesson",
        )

        updated = await client.call_tool(
            "memory_update_lesson",
            {"id": lesson_id, "outcome": "Инструмент обновления ответил."},
        )
        check(updated.structured_content["updated"] is True, "урок обновлён")

        tags = await client.call_tool("memory_tags", {})
        tag_names = {
            str(item["name"]).casefold()
            for item in tags.structured_content["tags"]
        }
        check("проверка" in tag_names, "справочник меток видит новую метку")

        listed = await client.call_tool(
            "memory_list_lessons", {"limit": 5, "compact": True}
        )
        rows = listed.structured_content["lessons"]
        check(
            bool(rows)
            and "lesson" not in rows[0]
            and set(rows[0]) == {"id", "title", "tags", "created_at", "updated_at"},
            "compact-список отдаёт индекс без тел",
        )

        removed = await client.call_tool("memory_delete_lesson", {"id": lesson_id})
        check(removed.structured_content["deleted"] is True, "урок удалён")

        stats = await client.call_tool("memory_stats", {})
        check(
            stats.structured_content["lessons"] == health.get("lessons", 0),
            f"статистика: уроков {stats.structured_content['lessons']}",
        )

    if failures:
        print(f"\nне прошло проверок: {len(failures)}")
        return 1
    print("\nвсе проверки прошли")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
