"""Живая проверка службы: панель, MCP-инструменты и памятка агента.

Скрипт обращается к уже запущенной службе по HTTP. Ему не нужен вычислитель:
страницы обязаны открываться и без него, а смысловой поиск проверяется только
при наличии уроков (и честно сообщает degraded, если звено расчёта недоступно).
"""
from __future__ import annotations

import argparse
import asyncio
import html
import json
import sys
import urllib.error
import urllib.parse
import urllib.request

PAGES = [
    ("/", "Память агента"),
    ("/search", "Поиск"),
    ("/lessons", "Уроки"),
    ("/tags", "Метки"),
    ("/status", "Состояние"),
]

REQUIRED_TOOLS = {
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


def get(url: str, timeout: float = 15.0) -> str:
    with urllib.request.urlopen(url, timeout=timeout) as response:
        if response.status != 200:
            raise RuntimeError(f"{url}: HTTP {response.status}")
        return response.read().decode("utf-8")


def initialize(base: str) -> dict:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-06-18",
            "capabilities": {},
            "clientInfo": {"name": "verify-ui", "version": "1"},
        },
    }
    request = urllib.request.Request(
        f"{base}/mcp",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
        },
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        body = response.read().decode("utf-8")
    if body.lstrip().startswith("{"):
        return json.loads(body)["result"]
    for line in body.splitlines():
        if line.startswith("data: "):
            return json.loads(line[6:])["result"]
    raise RuntimeError(f"не разобрать ответ initialize: {body[:200]!r}")


async def mcp_checks(base: str) -> dict:
    from mcp.client import Client

    async with Client(f"{base}/mcp") as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        missing = REQUIRED_TOOLS - names
        if missing:
            raise RuntimeError(f"нет инструментов: {sorted(missing)}")
        stats = (await client.call_tool("memory_stats", {})).structured_content or {}
        search = None
        if stats.get("lessons"):
            search = (
                await client.call_tool(
                    "memory_search", {"query": "проверка панели", "limit": 3}
                )
            ).structured_content
        return {"tools": sorted(names), "stats": stats, "search": search}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:49510", help="базовый адрес службы")
    args = parser.parse_args()
    base = args.url.rstrip("/")

    health = json.loads(get(f"{base}/health"))
    if health.get("status") != "ok":
        raise SystemExit(f"/health вернул {health}")
    print(f"ok   /health: {health.get('service')} {health.get('version')}")

    for path, marker in PAGES:
        body = get(base + path)
        if marker not in body:
            raise SystemExit(f"{path}: нет маркера {marker!r}")
        print(f"ok   {path}: {len(body)} байт, {marker!r} на месте")

    init = initialize(base)
    instructions = str(init.get("instructions") or "")
    for phrase in ("сохраняй урок сам", "скажи об этом пользователю", "memory_update_lesson"):
        if phrase.casefold() not in instructions.casefold():
            raise SystemExit(f"в памятке нет фразы {phrase!r}")
    print(f"ok   памятка агента: {len(instructions)} символов, обучение и отчёт об ошибках")

    result = asyncio.run(mcp_checks(base))
    print(f"ok   MCP: {len(result['tools'])} инструментов, уроков {result['stats'].get('lessons')}")

    search = result["search"]
    if search:
        mode = str(search.get("mode"))
        if "dense" not in mode:
            raise SystemExit(f"поиск вернул неожиданный режим: {mode}")
        print(f"ok   поиск: mode={mode}, degraded={search.get('degraded')}")
        first = (
            search["results"][0]["versions"][0]["title"]
            if search.get("results")
            else ""
        )
        if first:
            page = get(f"{base}/search?q=" + urllib.parse.quote(first))
            if html.escape(first) not in page:
                raise SystemExit("страница поиска не показала найденный урок")
            print(f"ok   /search?q=…: урок {first!r} на странице")
    else:
        print("—    уроков нет: смысловой поиск не проверялся")

    print("\nвсе проверки прошли")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (urllib.error.URLError, RuntimeError) as error:
        raise SystemExit(f"ошибка: {error}") from error
