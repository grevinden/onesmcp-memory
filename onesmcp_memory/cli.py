"""Запуск службы: один процесс и один порт — MCP и панель NiceGUI."""
from __future__ import annotations

import anyio

from .config import Settings, print_settings
from .server import build_server
from .webapp import install, run


def main() -> None:
    settings = Settings.from_env()
    settings.validate()
    print_settings(settings)
    server, service = build_server(settings)
    install(server, service, settings)
    try:
        run(settings)
    finally:
        anyio.run(service.close)


if __name__ == "__main__":
    main()
