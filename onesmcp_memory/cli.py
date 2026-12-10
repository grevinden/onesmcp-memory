"""Запуск службы: один MCP-сервер на streamable HTTP."""
from __future__ import annotations

import anyio

from .config import Settings, print_settings
from .server import build_server


def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    print_settings(settings)
    server, service = build_server(settings)
    try:
        server.run(
            "streamable-http",
            host=settings.host,
            port=settings.port,
            streamable_http_path="/mcp",
        )
    finally:
        anyio.run(service.close)


if __name__ == "__main__":
    main()
