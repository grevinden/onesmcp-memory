"""Одно приложение службы: MCP на ``/mcp`` и панель NiceGUI на ``/``.

MCP-приложение остаётся отдельным Starlette-приложением со своим жизненным
циклом: маршруты переносятся в FastAPI-приложение NiceGUI, а lifespan MCP
входит в общий lifespan. Так у службы один порт и один процесс, а панель
видит ту же службу памяти, что и агент, — без второго источника правды.
"""
from __future__ import annotations

import os
import secrets
import time
from contextlib import asynccontextmanager

from nicegui import app as ng_app
from nicegui import ui

from . import ui_pages  # noqa: F401 — страницы регистрируются при импорте
from .config import Settings

_installed = False


def install(server, service, settings: Settings) -> None:
    """Встроить MCP в приложение NiceGUI. Один процесс — одна установка."""
    global _installed
    if _installed:
        raise RuntimeError("приложение уже собрано: один процесс — одна служба")
    ng_app.state.memory = service
    ng_app.state.mcp_server = server
    ng_app.state.started_at = time.time()
    ng_app.state.settings = settings

    mcp_app = server.streamable_http_app(
        streamable_http_path="/mcp", host=settings.host
    )
    # Маршруты MCP (/mcp и /health) идут первыми: панель не должна их заслонить.
    ng_app.router.routes[0:0] = list(mcp_app.routes)

    original_lifespan = ng_app.router.lifespan_context

    @asynccontextmanager
    async def lifespan(app):
        # Оба цикла — часть одного приложения: панель и MCP.
        async with (
            original_lifespan(app),
            mcp_app.router.lifespan_context(mcp_app),
        ):
            yield

    ng_app.router.lifespan_context = lifespan
    _installed = True


def run(settings: Settings) -> None:
    ui.run(
        host=settings.host,
        port=settings.port,
        title="Память агента · one-s-mcp",
        dark=None,
        show=False,
        reload=False,
        prod_js=True,
        fastapi_docs=False,
        show_welcome_message=False,
        # Потоковый HTTP MCP не сжимаем: клиенты читают тело как есть.
        gzip_middleware_factory=None,
        storage_secret=os.environ.get("ONESMCP_MEMORY_UI_SECRET")
        or secrets.token_urlsafe(32),
        uvicorn_logging_level="info",
    )


def get_service():
    service = getattr(ng_app.state, "memory", None)
    if service is None:
        raise RuntimeError("служба памяти ещё не собрана")
    return service
