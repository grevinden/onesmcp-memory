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
    "Память уроков агента — общая база знаний между сессиями. "
    "Перед похожей задачей ищи memory_search: возможно, урок уже есть. "
    "После нетривиальной работы сохраняй урок сам, без напоминания пользователя: "
    "что было, что сделал, что получилось и какое правило следует на будущее "
    "(memory_add_lesson). Пиши коротко и проверяемо; секреты, пароли и токены "
    "не сохраняй. Если урок оказался неверным, неполным или неточным — исправь "
    "его через memory_update_lesson; прежняя версия остаётся в истории, у правки "
    "есть дата (created_at — создание, updated_at — последнее изменение), "
    "историю смотри через memory_history. Если к уроку относятся полезные "
    "интернет-ресурсы — источник урока или, наоборот, то, что стоит изучить "
    "дальше, — добавь их в links с коротким описанием. Если инструмент памяти "
    "вернул ошибку "
    "или в ответе поиска есть degraded — обязательно скажи об этом пользователю: "
    "что именно не сработало и что это значит. Не выдавай неполный результат "
    "за полный и не скрывай причину."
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
            "tags — короткие метки для фильтра. links — связанные интернет-ресурсы: "
            "[{url, description}], только http(s). Если такой урок уже есть, "
            "вернётся duplicate=true и существующий id. Сохраняй уроки сам, "
            "когда задача дала проверяемый вывод на будущее. Секреты не сохранять."
        ),
    )
    async def memory_add_lesson(
        title: str,
        lesson: str,
        situation: str = "",
        action: str = "",
        outcome: str = "",
        tags: list[str] | None = None,
        links: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return await service.add_lesson(
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            links=links,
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
        description=(
            "Показать урок целиком по id. include_history=true добавит прошлые "
            "версии с датами."
        ),
    )
    async def memory_get_lesson(id: int, include_history: bool = False) -> dict[str, Any]:
        return service.get_lesson(id, include_history=include_history)

    @server.tool(
        name="memory_history",
        description=(
            "История правок урока: прошлые версии полей и дата, когда версия "
            "была заменена (archived_at). Номеров версий нет — есть даты."
        ),
    )
    async def memory_history(id: int) -> dict[str, Any]:
        return service.revisions(id)

    @server.tool(
        name="memory_update_lesson",
        description=(
            "Исправить урок по id: переданные поля заменяются, остальные "
            "остаются как были. Векторы пересчитываются. Прежняя версия "
            "сохраняется в истории с датой. Пустая строка очищает поле; "
            "чтобы не менять — не передавай его. links заменяет список ссылок "
            "целиком; [] очищает. Если значения совпадают, "
            "вернётся unchanged=true и версия не создаётся."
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
        links: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        return await service.update_lesson(
            id,
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            links=links,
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
            "query — подстрока в тексте, offset — пропустить первые N."
        ),
    )
    async def memory_list_lessons(
        limit: int = 20,
        offset: int = 0,
        tags: list[str] | None = None,
        query: str | None = None,
    ) -> dict[str, Any]:
        return service.list_lessons(
            limit=limit, offset=offset, tags=tags, query=query
        )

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
