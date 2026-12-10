"""MCP-обёртка памяти: инструменты, которые видит агент.

Инструменты тонкие: проверки и смысл — в ``service.py``. Здесь только имена,
описания и форма ответа. Описания написаны так, чтобы модель понимала, когда
звать память: «сохрани урок», «найди похожие», «покажи последние».
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import __version__
from .config import Settings
from .service import MemoryService

INSTRUCTIONS = (
    "Память уроков агента. Сохраняй сюда выводы, которые дорого получать "
    "повторно: что было, что сделал, что получилось и какое правило из этого "
    "следует. Перед похожей задачей ищи memory_search — возможно, урок уже есть. "
    "Не сохраняй секреты, пароли и токены."
)


def build_server(
    settings: Settings, service: MemoryService | None = None
) -> tuple[MCPServer, MemoryService]:
    """Собрать сервер и службу; закрывает службу вызывающий."""
    service = service or MemoryService(settings)
    server = MCPServer(
        name="onesmcp-memory",
        title="Память уроков",
        instructions=INSTRUCTIONS,
        version=__version__,
        log_level="INFO",
    )
    _register_tools(server, service)
    _register_health(server, service)
    return server, service


def _register_tools(server: MCPServer, service: MemoryService) -> None:
    @server.tool(
        name="memory_add_lesson",
        description=(
            "Сохранить урок в память. Обязательны title и lesson (вывод). "
            "situation — что было, action — что сделал, outcome — что получилось. "
            "tags — короткие метки для фильтра. Если такой урок уже есть, "
            "вернётся duplicate=true и существующий id. Секреты не сохранять."
        ),
    )
    async def memory_add_lesson(
        title: str,
        lesson: str,
        situation: str = "",
        action: str = "",
        outcome: str = "",
        tags: list[str] | None = None,
        source: str = "",
    ) -> dict[str, Any]:
        return await service.add_lesson(
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            source=source,
        )

    @server.tool(
        name="memory_search",
        description=(
            "Найти уроки по смыслу. Поиск гибридный: dense, sparse и ColBERT, "
            "верхушка переранжируется. Возвращает mode и degraded — если звено "
            "расчёта старое, это видно в ответе, а не замалчивается. "
            "tags сужают поиск до уроков со всеми указанными метками."
        ),
    )
    async def memory_search(
        query: str,
        limit: int = 5,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        return await service.search(query, limit=limit, tags=tags)

    @server.tool(
        name="memory_get_lesson",
        description="Показать урок целиком по id.",
    )
    async def memory_get_lesson(id: int) -> dict[str, Any]:
        return service.get_lesson(id)

    @server.tool(
        name="memory_update_lesson",
        description=(
            "Исправить урок по id: переданные поля заменяются, остальные "
            "остаются как были. Векторы пересчитываются. Пустая строка очищает "
            "поле; чтобы не менять — не передавай его."
        ),
    )
    async def memory_update_lesson(
        id: int,
        title: str | None = None,
        lesson: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        outcome: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
    ) -> dict[str, Any]:
        return await service.update_lesson(
            id,
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            source=source,
        )

    @server.tool(
        name="memory_delete_lesson",
        description="Удалить урок по id. Действие необратимо.",
    )
    async def memory_delete_lesson(id: int) -> dict[str, Any]:
        return service.delete_lesson(id)

    @server.tool(
        name="memory_list_lessons",
        description=(
            "Последние уроки без поиска: свежие сверху. tags — фильтр по меткам, "
            "offset — пропустить первые N."
        ),
    )
    async def memory_list_lessons(
        limit: int = 20,
        offset: int = 0,
        tags: list[str] | None = None,
    ) -> dict[str, Any]:
        return service.list_lessons(limit=limit, offset=offset, tags=tags)

    @server.tool(
        name="memory_stats",
        description=(
            "Состояние памяти: сколько уроков, какие представления сохранены, "
            "размер базы и пределы поиска."
        ),
    )
    async def memory_stats() -> dict[str, Any]:
        return service.stats()


def _register_health(server: MCPServer, service: MemoryService) -> None:
    @server.custom_route("/health", methods=["GET"], name="health")
    async def health(_request: Request) -> JSONResponse:
        return JSONResponse(
            {
                "status": "ok",
                "service": "onesmcp-memory",
                "version": __version__,
                "lessons": service.store.count(),
                "db": str(service.store.path),
            }
        )
