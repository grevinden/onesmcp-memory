"""MCP-обёртка памяти: инструменты, которые видит агент.

Инструменты тонкие: проверки и смысл — в ``service.py``. Здесь только имена,
описания и форма ответа. Описания написаны так, чтобы модель понимала, когда
звать память: «сохрани урок», «найди похожие», «покажи последние».
"""
from __future__ import annotations

from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from starlette.requests import Request
from starlette.responses import JSONResponse

from . import __version__
from .config import Settings
from .service import MemoryService

INSTRUCTIONS = (
    "Память уроков агента — общая база знаний между сессиями. "
    "Перед похожей задачей ищи memory_search: возможно, урок уже есть. "
    "Запрос пиши коротко и по делу: главные слова и точные имена, команды и "
    "фразы — в начало, потому что начало запроса сильнее влияет на вектор; "
    "без вводных слов, одна тема на запрос. Пустой ответ или hint о пороге — "
    "повод переформулировать: другие слова, точный термин или фраза. "
    "memory_search отдаёт уроки: lesson_id — ключ группировки, внутри — все "
    "версии этого урока по убыванию реранкера. Ни одна версия не главная и не "
    "«текущая»: revision=null — текст, который сейчас лежит в записи урока, "
    "число — прошлая версия из истории; это маркер хранения, не признак "
    "истины. Если версий несколько, не бери первую автоматически: сравни "
    "scores/ranks/даты и прочитай нужные тела через memory_get_lesson "
    "(без revision — запись урока, с revision=<id> — конкретную версию), "
    "при необходимости несколько. Текста в выдаче нет. Фильтры min_scores и "
    "max_ranks отбирают версии по коэффициентам и местам. Поиск возвращает все "
    "уроки выше порога: листать выдачу не нужно. Если уроков нужно больше, чем "
    "дал поиск, обойди тему через memory_list_lessons (compact=true — только "
    "id, title, tags и даты, без тел). Точные метки смотри через memory_tags, "
    "а не угадывай. "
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
            "[{url, description}], только http(s). Дубликат — только урок, у "
            "которого совпали все поля (title, situation, action, outcome, lesson, "
            "tags, links): тогда вернётся duplicate=true, created=false и id "
            "существующего урока. Этот id нельзя удалять: урок не создан тобой. "
            "Отличие хотя бы в одном поле — это новый урок, created=true; если при "
            "этом совпали title и lesson, в ответе будет similar_to=<id> — сосед, "
            "который, возможно, требует правки, а не второго урока. Сохраняй "
            "уроки сам, когда задача дала проверяемый вывод на будущее. "
            "Секреты не сохранять."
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
        try:
            return await service.add_lesson(
                title=title,
                lesson=lesson,
                situation=situation,
                action=action,
                outcome=outcome,
                tags=tags,
                links=links,
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_search",
        description=(
            "Найти уроки по смыслу. Поиск гибридный: dense, sparse, точные слова "
            "и ColBERT, верхушка переранжируется; версии ниже порога "
            "релевантности отбрасываются, кроме exact_match — версии, где все "
            "слова запроса нашлись буквально: она видна и ниже порога. Порог "
            "min_rerank намеренно низкий, чтобы не терять слабые смысловые "
            "попадания. Запрос — короткая поисковая фраза, а не "
            "вопрос: главные слова и точные имена/команды — в начало (чем ближе "
            "к началу, тем больше вес в векторном представлении); без вводных "
            "слов, одна тема на запрос. Пустые results и hint — подходящих уроков "
            "нет, переформулируй. Возвращает уроки: lesson_id — ключ группировки, "
            "внутри — все версии урока по убыванию реранкера. Ни одна версия не "
            "главная: revision=null — текст в самой записи урока, число — прошлая "
            "версия; это маркер хранения, не признак истины. При нескольких "
            "версиях не бери первую автоматически — сравни scores, ranks и даты. "
            "У каждой версии title, tags, даты, scores (dense, sparse, colbert, "
            "lexical, rrf, rerank) и ranks. Текста нет: читай нужные тела через "
            "memory_get_lesson, версию — с revision=<id>. "
            "min_scores отбирает версии по нижним границам коэффициентов "
            "(например {\"rerank\": 0.2, \"dense\": 0.5}), max_ranks — по верхним "
            "границам мест ({\"rerank\": 3} — только первые три версии); отдаются "
            "лишь прошедшие оба фильтра. По умолчанию отдаёт все уроки выше порога "
            "(до rerank_limit); limit 1…50 ограничивает число уроков, версии "
            "каждого отдаются все, но за проход переранжируется не больше "
            "rerank_limit уроков. Для узкой задачи ставь limit 3–5; шумную "
            "выдачу отсекай min_scores. tags сужают поиск до уроков со всеми "
            "указанными метками; список меток — memory_tags. mode и degraded "
            "показывают, что реально работало. "
            "total_lessons — сколько уроков в базе, candidates — сколько прошло "
            "отбор до реранка, min_rerank — порог, below_threshold — сколько "
            "версий отсеял порог, filtered — сколько отсеяли min_scores/max_ranks, "
            "hint — что делать, если выдача пуста."
        ),
    )
    async def memory_search(
        query: str,
        limit: int | None = None,
        tags: list[str] | None = None,
        min_scores: dict[str, float] | None = None,
        max_ranks: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        try:
            return await service.search(
                query,
                limit=limit,
                tags=tags,
                compact=True,
                min_scores=min_scores,
                max_ranks=max_ranks,
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_get_lesson",
        description=(
            "Показать урок целиком по id. revision — id версии из выдачи поиска; "
            "без него — текст, лежащий в записи урока (не «главная» версия). "
            "Если в выдаче было несколько версий, читай их по revision=<id>. "
            "include_history=true добавит все прошлые версии с датами."
        ),
    )
    async def memory_get_lesson(
        id: int, revision: int | None = None, include_history: bool = False
    ) -> dict[str, Any]:
        try:
            return service.get_lesson(
                id, include_history=include_history, revision=revision
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_history",
        description=(
            "История правок урока: прошлые версии с id (revision), датами "
            "создания, правки и замены (archived_at). Читать конкретную версию — "
            "memory_get_lesson(revision=<id>)."
        ),
    )
    async def memory_history(id: int) -> dict[str, Any]:
        try:
            return service.revisions(id)
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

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
        try:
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
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_delete_lesson",
        description="Удалить урок по id. Действие необратимо.",
    )
    async def memory_delete_lesson(id: int) -> dict[str, Any]:
        try:
            return service.delete_lesson(id)
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_list_lessons",
        description=(
            "Последние уроки без поиска: свежие сверху. limit 1…50 (по умолчанию "
            "20), offset — пропустить первые N: так листай страницами, чтобы "
            "обойти тему целиком. tags — фильтр по меткам, query — подстрока "
            "в тексте. compact=true — без тел уроков: только id, title, tags и "
            "даты. Для обзора и составления индекса бери compact=true — ответ "
            "в разы меньше."
        ),
    )
    async def memory_list_lessons(
        limit: int = 20,
        offset: int = 0,
        tags: list[str] | None = None,
        query: str | None = None,
        compact: bool = False,
    ) -> dict[str, Any]:
        try:
            return service.list_lessons(
                limit=limit,
                offset=offset,
                tags=tags,
                query=query,
                compact=compact,
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(str(exc)) from exc

    @server.tool(
        name="memory_tags",
        description=(
            "Справочник меток: каждая метка и число уроков с ней, по убыванию "
            "частоты. Точные имена для tags в memory_search и "
            "memory_list_lessons — отсюда, а не из догадок: регистр не важен, "
            "но опечатка не найдёт ничего."
        ),
    )
    async def memory_tags() -> dict[str, Any]:
        return service.tags()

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
