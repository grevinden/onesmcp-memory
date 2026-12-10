"""Живая проверка контейнера памяти: запуск, /health, MCP и том с базой.

Скрипт сам поднимает контейнер из готового образа, ждёт готовности,
подключается настоящим MCP-клиентом и проверяет, что база легла в смонтированный
каталог. Docker нужен на машине запуска; служба расчёта не нужна — проверяются
транспорт, инструменты и хранилище, а не смысловой поиск.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

REQUIRED_TOOLS = {
    "memory_add_lesson",
    "memory_search",
    "memory_get_lesson",
    "memory_update_lesson",
    "memory_delete_lesson",
    "memory_list_lessons",
    "memory_stats",
}


def docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["docker", *args], check=check, capture_output=True, text=True, encoding="utf-8"
    )


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait_health(url: str, timeout: float = 90.0) -> dict:
    deadline = time.monotonic() + timeout
    last_error = "нет ответа"
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001 — ждём, пока служба поднимется
            last_error = repr(exc)
            time.sleep(0.5)
    raise SystemExit(f"контейнер не ответил на {url}: {last_error}")


async def mcp_checks(url: str) -> dict:
    from mcp.client import Client

    async with Client(url) as client:
        listed = await client.list_tools()
        names = {tool.name for tool in listed.tools}
        missing = REQUIRED_TOOLS - names
        if missing:
            raise SystemExit(f"нет инструментов: {sorted(missing)}")
        result = await client.call_tool("memory_stats", {})
        return result.structured_content or {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="тег образа, например onesmcp-memory:ci")
    parser.add_argument("--timeout", type=float, default=90.0, help="ожидание готовности, секунды")
    args = parser.parse_args()

    if shutil.which("docker") is None:
        raise SystemExit("docker не найден в PATH")

    port = free_port()
    name = f"onesmcp-memory-check-{os.getpid()}"
    data_dir = Path(tempfile.mkdtemp(prefix="onesmcp-memory-data-"))
    base = f"http://127.0.0.1:{port}"

    print(f"ok   образ: {args.image}")
    docker(
        "run",
        "-d",
        "--name",
        name,
        "-p",
        f"127.0.0.1:{port}:49510",
        "-v",
        f"{data_dir.as_posix()}:/data",
        args.image,
    )
    try:
        health = wait_health(f"{base}/health", args.timeout)
        if health.get("status") != "ok":
            raise SystemExit(f"/health вернул {health}")
        print(f"ok   /health: {health.get('service')} {health.get('version')}")

        uid = docker("exec", name, "id", "-u").stdout.strip()
        if uid == "0":
            raise SystemExit("контейнер работает под root")
        print(f"ok   непривилегированный пользователь: uid {uid}")

        stats = asyncio.run(mcp_checks(f"{base}/mcp"))
        if stats.get("db_path") != "/data/memory.db":
            raise SystemExit(f"неожиданный путь базы: {stats.get('db_path')}")
        print(f"ok   MCP: 7 инструментов, уроков {stats.get('lessons')}")

        db_file = data_dir / "memory.db"
        if not db_file.is_file():
            raise SystemExit(f"база не появилась в томе: {data_dir}")
        print(f"ok   том: {db_file} ({db_file.stat().st_size} байт)")
    finally:
        docker("rm", "-f", name, check=False)
        shutil.rmtree(data_dir, ignore_errors=True)

    print("\nвсе проверки прошли")


if __name__ == "__main__":
    sys.exit(main())
