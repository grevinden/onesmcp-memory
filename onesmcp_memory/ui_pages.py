"""Панель памяти: обзор, поиск, уроки, метки и состояние службы."""
from __future__ import annotations

import asyncio
import json
import math
from datetime import date, timedelta
from urllib.parse import quote

from nicegui import app as ng_app
from nicegui import context as ng_context
from nicegui import run as ng_run
from nicegui import ui

from . import __version__
from .server import INSTRUCTIONS
from .ui_dialogs import (
    export_memory,
    open_delete_dialog,
    open_import_dialog,
    open_lesson_detail,
    open_lesson_form,
)
from .ui_theme import (
    empty_state,
    fmt_dt,
    human_bytes,
    metric_card,
    panel_head,
    relative_dt,
    shell,
    tag_style,
)

PAGE_SIZE = 20
SCORE_ROWS = (
    ("dense", "dense"),
    ("sparse", "sparse"),
    ("colbert", "ColBERT"),
    ("lexical", "точные слова"),
    ("rrf", "RRF"),
    ("rerank", "rerank"),
)


def _service():
    service = getattr(ng_app.state, "memory", None)
    if service is None:
        raise RuntimeError("служба памяти ещё не собрана")
    return service


def _quote(value: str) -> str:
    return quote(value, safe="")


def _params() -> dict[str, str]:
    try:
        return dict(ng_context.client.request.query_params)
    except Exception:  # noqa: BLE001 — вне запроса параметров нет
        return {}


async def _io(fn, *args, **kwargs):
    return await ng_run.io_bound(fn, *args, **kwargs)


async def _embeddings_status(service) -> dict:
    try:
        return await asyncio.wait_for(service.embeddings_status(), timeout=3.0)
    except Exception as error:  # noqa: BLE001 — панель не должна падать из-за сети
        return {
            "reachable": False,
            "url": service.settings.embeddings_url,
            "error": f"проверка не удалась: {error}",
        }


def _page_error(title: str, error: Exception) -> None:
    with shell("overview", "Обзор", "Память агента"):
        empty_state("error", title, str(error))


@ui.page("/")
async def dashboard() -> None:
    service = _service()
    try:
        stats = await _io(service.stats)
        recent = await _io(service.list_lessons, limit=6)
        tags = await _io(service.tags)
        exported = await _io(service.export_lessons)
    except Exception as error:  # noqa: BLE001
        _page_error("Служба памяти недоступна", error)
        return
    status = await _embeddings_status(service)
    lessons = exported["lessons"]

    with shell("overview", "Обзор", "Что сейчас в памяти и как отвечает расчёт"):
        with ui.element("div").classes("hero fade-in w-full"):
            with ui.row().classes("w-full items-center justify-between no-wrap"):
                with ui.column().classes("gap-1"):
                    ui.label("Память агента").classes("hero-title")
                    ui.label(
                        "Уроки, которые агент сохраняет сам: здесь видно, что он "
                        "получит при поиске, и можно поправить любой вывод."
                    ).classes("hero-text")
                with ui.row().classes("gap-2"):
                    ui.button(
                        "Найти урок",
                        icon="search",
                        on_click=lambda: ui.navigate.to("/search"),
                    ).props("unelevated color=primary")
                    ui.button(
                        "Добавить урок",
                        icon="add",
                        on_click=lambda: ui.navigate.to("/lessons?new=1"),
                    ).props("outline color=primary")

        with ui.element("div").classes(
            "grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 w-full stagger"
        ):
            metric_card(
                "menu_book",
                str(stats["lessons"]),
                "уроков в памяти",
                f"{stats['revisions']} правок в истории",
                "cyan",
            )
            metric_card("sell", str(stats["tags"]), "меток", "фильтры для поиска", "violet")
            metric_card(
                "database",
                human_bytes(stats["db_bytes"]),
                "размер базы",
                stats["db_path"],
                "green",
            )
            representations = stats["representations"]
            full = representations["lessons"] and (
                representations["colbert"] == representations["lessons"]
            )
            metric_card(
                "layers",
                (
                    "3/3"
                    if full
                    else f"{sum(bool(representations[key]) for key in ('dense', 'sparse', 'colbert'))}/3"
                ),
                "представлений",
                "dense · sparse · colbert" if full else "есть уроки без ColBERT",
                "green" if full else "amber",
            )

        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-3 gap-4 w-full"):
            with ui.element("div").classes("panel xl:col-span-2"):
                with ui.element("div").classes("panel-pad"):
                    panel_head("Уроки по датам", "создание за последние 14 дней")
                _activity_chart(lessons)

            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    with ui.row().classes("w-full items-center justify-between"):
                        panel_head("Вычислитель", "служба расчёта")
                        _status_badge(bool(status.get("reachable")))
                    with ui.column().classes("gap-2 w-full").style("margin-top:14px"):
                        _status_line("адрес", str(status.get("url", "")))
                        _status_line("задержка", f"{status.get('latency_ms', '—')} мс")
                        _status_line("версия", str(status.get("version") or "—"))
                        capabilities = status.get("capabilities") or []
                        with ui.row().classes("gap-1 flex-wrap").style("margin-top:4px"):
                            for capability in ("dense", "sparse", "colbert"):
                                ok = capability in capabilities
                                ui.label(capability if ok else f"{capability} нет").classes(
                                    "chip-soft " + ("chip-ok" if ok else "chip-warn")
                                )
                    if not status.get("reachable"):
                        ui.label(str(status.get("error", ""))).classes("chip-warn").style(
                            "font-size:11.5px;padding:8px 10px;border-radius:10px;margin-top:10px"
                        )
                    ui.button(
                        "Подробнее", icon="arrow_forward", on_click=lambda: ui.navigate.to("/status")
                    ).props("flat color=primary dense").style("margin-top:8px")

        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-3 gap-4 w-full"):
            with ui.element("div").classes("panel xl:col-span-2"):
                with ui.element("div").classes("panel-pad"):
                    with ui.row().classes("w-full items-center justify-between"):
                        panel_head("Последние уроки", "свежие сверху")
                        ui.button(
                            "Все уроки",
                            on_click=lambda: ui.navigate.to("/lessons"),
                        ).props("flat dense color=primary")
                _recent_lessons(recent["lessons"])

            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    panel_head("Частые метки", "нажмите, чтобы отфильтровать")
                    with ui.row().classes("gap-2 flex-wrap").style("margin-top:14px"):
                        for item in tags["tags"][:14]:
                            name = item["name"]
                            with ui.element("span").classes("tag clickable").style(
                                tag_style(name)
                            ).on(
                                "click",
                                lambda _e, n=name: ui.navigate.to(
                                    f"/lessons?tag={_quote(n)}"
                                ),
                            ):
                                ui.label(name)
                                ui.label(str(item["count"])).classes("tag-count")
                        if not tags["tags"]:
                            ui.label("меток пока нет").classes("muted").style("font-size:12.5px")
                    ui.separator().style("margin:16px 0")
                    _status_line("история", f"{stats['revisions']} правок")
                    _status_line("средний ColBERT", f"{stats.get('avg_colbert_tokens', 0)} токенов")
                    _status_line("старейший урок", fmt_dt(stats.get("oldest_created_at")))


def _status_line(label: str, value: str) -> None:
    with ui.element("div").classes("status-line"):
        ui.label(label).classes("status-key")
        ui.label(value).classes("status-value")


def _status_badge(ok: bool) -> None:
    with ui.element("span").classes("chip-soft " + ("chip-ok" if ok else "chip-bad")):
        ui.icon("check_circle" if ok else "error", size="14px")
        ui.label("доступен" if ok else "недоступен")


def _activity_chart(lessons: list[dict]) -> None:
    days = [date.today() - timedelta(days=offset) for offset in range(13, -1, -1)]
    counts = {day.isoformat(): 0 for day in days}
    for lesson in lessons:
        key = str(lesson.get("created_at") or "")[:10]
        if key in counts:
            counts[key] += 1
    values = [counts[day.isoformat()] for day in days]
    labels = [day.strftime("%d.%m") for day in days]
    options = {
        "tooltip": {"trigger": "axis"},
        "grid": {"left": 34, "right": 18, "top": 22, "bottom": 30},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisTick": {"show": False},
            "axisLine": {"lineStyle": {"color": "rgba(148,163,184,.35)"}},
            "axisLabel": {"color": "#94a3b8", "fontSize": 10},
        },
        "yAxis": {
            "type": "value",
            "minInterval": 1,
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,.16)"}},
            "axisLabel": {"color": "#94a3b8", "fontSize": 10},
        },
        "series": [
            {
                "type": "bar",
                "data": values,
                "barWidth": "48%",
                "itemStyle": {
                    "borderRadius": [7, 7, 0, 0],
                    "color": {
                        "type": "linear",
                        "x": 0,
                        "y": 0,
                        "x2": 0,
                        "y2": 1,
                        "colorStops": [
                            {"offset": 0, "color": "#06b6d4"},
                            {"offset": 1, "color": "rgba(124,58,237,.55)"},
                        ],
                    },
                },
            }
        ],
    }
    with ui.element("div").style("padding:0 10px 12px"):
        ui.echart(options).classes("w-full").style("height:210px")


def _recent_lessons(lessons: list[dict]) -> None:
    if not lessons:
        empty_state("book", "Пока пусто", "Агент сохранит первый урок — он появится здесь.")
        return
    with ui.column().classes("w-full gap-0"):
        for index, lesson in enumerate(lessons):
            row = ui.element("div").classes("w-full").style(
                "padding:13px 22px;border-top:1px solid var(--line);cursor:pointer"
            )
            with row:
                with ui.row().classes("w-full items-center no-wrap gap-3"):
                    ui.label(str(index + 1)).classes("muted num").style(
                        "width:18px;font-size:12px"
                    )
                    with ui.column().classes("gap-0 col-grow"):
                        ui.label(lesson["title"]).style("font-weight:650;font-size:13.5px")
                        with ui.row().classes("gap-2 items-center"):
                            ui.label(relative_dt(lesson.get("updated_at"))).classes("muted").style(
                                "font-size:11.5px"
                            )
                            for name in lesson["tags"][:3]:
                                ui.label(name).classes("tag").style(
                                    tag_style(name) + ";font-size:10.5px;padding:1px 8px"
                                )
                    ui.icon("chevron_right").style("color:var(--muted)")
            row.on(
                "click",
                lambda _e, lid=lesson["id"]: ui.navigate.to(f"/lessons?open={lid}"),
            )


# ---------------------------------------------------------------- поиск


@ui.page("/search")
async def search_page() -> None:
    service = _service()
    params = _params()
    initial = (params.get("q") or "").strip()
    try:
        tags = await _io(service.tags)
    except Exception as error:  # noqa: BLE001
        _page_error("Служба памяти недоступна", error)
        return

    with shell(
        "search",
        "Поиск",
        "То же, что получает агент, — с оценками каждого этапа и режимом ответа",
    ):
        with ui.element("div").classes("search-panel fade-in w-full"):
            with ui.row().classes("w-full items-center gap-3 no-wrap"):
                search_input = (
                    ui.input(
                        value=initial,
                        placeholder="Опишите ситуацию: ошибка, инструмент, задача…",
                    )
                    .props("borderless dense debounce=450")
                    .classes("search-input col-grow")
                )
                search_button = ui.button(icon="search").props(
                    "unelevated round color=primary size=lg"
                )
            with ui.row().classes("w-full items-center gap-3 flex-wrap").style(
                "margin-top:6px"
            ):
                tags_select = (
                    ui.select(
                        [item["name"] for item in tags["tags"]],
                        label="Метки",
                        multiple=True,
                        clearable=True,
                        with_input=True,
                    )
                    .props("outlined dense use-chips")
                    .classes("min-w-64 col-grow")
                )
                limit_select = (
                    ui.select([3, 5, 10, 20], value=5, label="Ответов")
                    .props("outlined dense")
                    .classes("w-32")
                )
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.label("например:").classes("muted").style("font-size:11.5px")
                    for example in ("проведение документа", "windows служба", "nicegui"):
                        with ui.element("span").classes("chip-soft example-chip").on(
                            "click",
                            lambda _e, text=example: _use_example(
                                search_input, text, run_search
                            ),
                        ):
                            ui.label(example)

        results = ui.column().classes("w-full gap-3")

        async def run_search() -> None:
            query = (search_input.value or "").strip()
            results.clear()
            if not query:
                with results:
                    empty_state(
                        "manage_search",
                        "Введите запрос",
                        "Поиск идёт по смыслу: dense, sparse и ColBERT, затем переранжирование.",
                    )
                return
            search_button.props("loading")
            with results:
                with ui.row().classes("w-full justify-center").style("padding:30px"):
                    ui.spinner(size="lg", color="primary")
            try:
                payload = await service.search(
                    query,
                    limit=int(limit_select.value or 5),
                    tags=list(tags_select.value or []),
                )
            except Exception as error:  # noqa: BLE001
                results.clear()
                with results:
                    with ui.element("div").classes("panel panel-pad w-full"):
                        ui.label("Поиск не выполнен").classes("panel-title")
                        ui.label(str(error)).classes("chip-bad").style(
                            "margin-top:8px;padding:8px 10px;border-radius:10px"
                        )
                ui.notify("Поиск не выполнен", type="negative")
                return
            finally:
                search_button.props(remove="loading")
            _render_search_results(results, payload)

        async def apply_filters() -> None:
            if (search_input.value or "").strip():
                await run_search()

        search_input.on("keydown.enter", lambda _e: run_search())
        search_input.on_value_change(lambda _e: run_search())
        tags_select.on_value_change(lambda _e: apply_filters())
        limit_select.on_value_change(lambda _e: apply_filters())
        search_button.on_click(run_search)

        if initial:
            # Поиск идёт секунды, а NiceGUI строит страницу не дольше
            # response_timeout (3 с). Ждать его внутри построения нельзя:
            # страница отдаётся сразу, поиск стартует после подключения клиента.
            ui.timer(0.05, run_search, once=True, immediate=False)
        else:
            with results:
                empty_state(
                    "manage_search",
                    "Что искать?",
                    "Запрос уходит в ту же службу, что и у агента. Ниже будет видно, "
                    "какие этапы работали и с какими оценками.",
                )


async def _use_example(field, text: str, runner) -> None:
    field.value = text
    await runner()


def _render_search_results(container, payload: dict) -> None:
    container.clear()
    mode = str(payload.get("mode") or "")
    degraded = payload.get("degraded") or []
    results = payload.get("results") or []
    with container:
        with ui.element("div").classes("panel w-full"):
            with ui.element("div").classes("panel-pad"):
                with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label("Режим ответа").classes("muted").style("font-size:12px")
                        for step in mode.split("+") if mode else []:
                            ui.label(step).classes("chip-soft chip-ok mode-chip")
                        if not mode:
                            ui.label("неизвестен").classes("chip-soft chip-warn")
                    with ui.row().classes("items-center gap-2 flex-wrap"):
                        ui.label(
                            f"кандидатов: {payload.get('candidates', 0)} "
                            f"из {payload.get('total_lessons', 0)} уроков"
                        ).classes("muted").style("font-size:12px")
                        ui.label(f"найдено: {len(results)}").classes("chip-soft chip-brand")
                for reason in degraded:
                    with ui.row().classes("items-center gap-2").style("margin-top:8px"):
                        ui.icon("warning", size="16px").style("color:var(--warn)")
                        ui.label(reason).classes("chip-warn").style(
                            "font-size:11.5px;padding:6px 10px;border-radius:9px"
                        )
                if not degraded:
                    ui.label(
                        "Деградации нет: все звенья расчёта ответили."
                    ).classes("muted").style("font-size:11.5px;margin-top:8px")

        if not results:
            with ui.element("div").classes("panel panel-pad w-full"):
                empty_state(
                    "search_off",
                    "Ничего не найдено",
                    "Попробуйте короче, другими словами или снимите фильтр "
                    "по меткам: результаты ниже порога не показываются.",
                )
            return

        maxima = {
            key: max(
                (float(item["scores"].get(key) or 0.0) for item in results), default=0.0
            )
            for key, _label in SCORE_ROWS
        }
        with ui.column().classes("w-full gap-3 stagger"):
            for position, item in enumerate(results, start=1):
                _result_card(container, item, position, maxima)

        with ui.expansion("Ответ агента целиком (JSON)", icon="data_object").classes(
            "w-full panel"
        ).style("padding:4px 12px"):
            ui.label(json.dumps(payload, ensure_ascii=False, indent=2)).classes("json-box")


def _result_card(container, item: dict, position: int, maxima: dict[str, float]) -> None:
    card = ui.element("div").classes("result-card w-full")
    with card:
        with ui.row().classes("w-full items-start gap-4 no-wrap"):
            ui.label(str(position)).classes(
                "rank-badge" + (" top" if position == 1 else "")
            )
            with ui.column().classes("gap-1 col-grow"):
                with ui.row().classes("items-center gap-2 flex-wrap"):
                    ui.label(item["title"]).style(
                        "font-weight:700;font-size:15px;letter-spacing:-.01em"
                    )
                    ui.label(f"#{item['id']}").classes("muted num").style("font-size:11.5px")
                    for name in item.get("tags", []):
                        ui.label(name).classes("tag").style(
                            tag_style(name) + ";font-size:10.5px;padding:1px 8px"
                        )
                ui.label(item["lesson"]).classes("field-text clamp").style("color:var(--muted)")
                with ui.row().classes("gap-3 items-center flex-wrap").style("margin-top:2px"):
                    ui.label(f"создан {fmt_dt(item.get('created_at'))}").classes("muted").style(
                        "font-size:11.5px"
                    )
                    ui.label(
                        f"изменён {relative_dt(item.get('updated_at'))}"
                    ).classes("muted").style("font-size:11.5px")
                    rank_bits = [
                        f"{name} #{rank}"
                        for name, rank in (item.get("ranks") or {}).items()
                        if rank
                    ]
                    if rank_bits:
                        ui.label(" · ".join(rank_bits)).classes("chip-soft").style(
                            "font-size:10.5px;padding:2px 8px"
                        )
            with ui.column().classes("result-metrics gap-1"):
                for key, label in SCORE_ROWS:
                    value = item["scores"].get(key)
                    if value is None:
                        continue
                    maximum = maxima.get(key) or 0.0
                    percent = min(100.0, max(3.0, float(value) / maximum * 100)) if maximum else 0.0
                    with ui.element("div").classes("score-row"):
                        ui.label(label).classes("score-label")
                        with ui.element("div").classes("score-track"):
                            ui.element("div").classes("score-fill").style(
                                f"width:{percent:.1f}%"
                            )
                        ui.label(f"{float(value):.3f}").classes("score-value num")
    card.on(
        "click",
        lambda _e, lid=item["id"]: open_lesson_detail(
            _service(), lid, on_changed=lambda: ui.navigate.reload()
        ),
    )


# ---------------------------------------------------------------- уроки


@ui.page("/lessons")
async def lessons_page() -> None:
    service = _service()
    params = _params()
    state = {
        "offset": 0,
        "query": (params.get("q") or "").strip(),
        "tag": (params.get("tag") or "").strip() or None,
        "selected": set(),
    }
    try:
        tags = await _io(service.tags)
    except Exception as error:  # noqa: BLE001
        _page_error("Служба памяти недоступна", error)
        return

    with shell("lessons", "Уроки", "Содержимое памяти: искать, читать, исправлять"):
        with ui.element("div").classes("panel w-full"):
            with ui.element("div").classes("panel-pad"):
                with ui.row().classes("w-full items-center gap-3 flex-wrap"):
                    query_input = (
                        ui.input(
                            placeholder="Фильтр по тексту…",
                            value=state["query"],
                        )
                        .props("outlined dense clearable debounce=450")
                        .classes("w-72")
                    )
                    tag_select = (
                        ui.select(
                            [item["name"] for item in tags["tags"]],
                            label="Метка",
                            value=state["tag"],
                            clearable=True,
                            with_input=True,
                        )
                        .props("outlined dense")
                        .classes("w-60")
                    )
                    ui.space()
                    ui.button("Экспорт", icon="download", on_click=lambda: export_memory(service)).props(
                        "flat color=primary"
                    ).tooltip("Скачать все уроки одним JSON")
                    ui.button(
                        "Импорт",
                        icon="upload",
                        on_click=lambda: open_import_dialog(service, on_done=after_change),
                    ).props("flat color=primary")
                    ui.button(
                        "Добавить урок",
                        icon="add",
                        on_click=lambda: open_lesson_form(service, on_saved=after_change),
                    ).props("unelevated color=primary")
            with ui.row().classes("w-full items-center justify-between").style(
                "padding:0 20px 12px"
            ):
                total_label = ui.label("").classes("muted").style("font-size:12.5px")
                bulk = ui.row().classes("items-center gap-2")
            rows = ui.column().classes("w-full gap-0")
            with ui.element("div").classes("panel-pad"):
                pager = ui.row().classes("w-full items-center justify-between")

        async def refresh_tags() -> None:
            fresh = await _io(service.tags)
            names = [item["name"] for item in fresh["tags"]]
            tag_select.options = names
            tag_select.update()

        async def after_change() -> None:
            await refresh_tags()
            await render()

        async def render() -> None:
            try:
                payload = await _io(
                    service.list_lessons,
                    limit=PAGE_SIZE,
                    offset=state["offset"],
                    tags=[state["tag"]] if state["tag"] else None,
                    query=state["query"] or None,
                )
            except Exception as error:  # noqa: BLE001
                rows.clear()
                with rows:
                    empty_state("error", "Не удалось прочитать уроки", str(error))
                return
            state["selected"].intersection_update(
                {lesson["id"] for lesson in payload["lessons"]}
            )
            total_label.set_text(
                f"{payload['total']} уроков" + (" по фильтру" if state["query"] or state["tag"] else "")
            )
            rows.clear()
            with rows:
                if not payload["lessons"]:
                    empty_state(
                        "menu_book",
                        "Уроков нет",
                        "Снимите фильтр или добавьте первый урок — агент тоже сможет это сделать.",
                    )
                for lesson in payload["lessons"]:
                    _lesson_row(lesson, state, rows, after_change, render)
            _render_pager(pager, payload, state, render)
            _render_bulk(bulk, state, service, after_change, render)

        async def on_filter(_event=None) -> None:
            state["query"] = (query_input.value or "").strip()
            state["tag"] = tag_select.value or None
            state["offset"] = 0
            state["selected"].clear()
            await render()

        query_input.on_value_change(on_filter)
        tag_select.on_value_change(on_filter)

        await render()

    if params.get("new"):
        open_lesson_form(service, on_saved=after_change)
    elif params.get("open"):
        try:
            lesson_id = int(params["open"])
        except ValueError:
            lesson_id = 0
        if lesson_id:
            await open_lesson_detail(service, lesson_id, on_changed=after_change)


def _lesson_row(lesson: dict, state: dict, rows, after_change, render) -> None:
    with ui.element("div").classes("lesson-row"):
        checkbox = ui.checkbox(value=lesson["id"] in state["selected"]).props("dense")
        checkbox.on_value_change(
            lambda event, lid=lesson["id"]: _select(state, lid, bool(event.value))
        )
        with ui.column().classes("gap-0 col-grow"):
            ui.label(lesson["title"]).classes("lesson-title").style("cursor:pointer").on(
                "click",
                lambda _e, lid=lesson["id"]: open_lesson_detail(
                    _service(), lid, on_changed=after_change
                ),
            )
            if lesson.get("situation"):
                ui.label(lesson["situation"]).classes("lesson-snippet")
            else:
                ui.label(lesson["lesson"]).classes("lesson-snippet")
            with ui.row().classes("gap-1 flex-wrap").style("margin-top:3px"):
                for name in lesson["tags"]:
                    ui.label(name).classes("tag").style(
                        tag_style(name) + ";font-size:10.5px;padding:1px 8px"
                    )
        with ui.column().classes("gap-0").style("min-width:150px"):
            ui.label(f"создан {fmt_dt(lesson['created_at'])}").classes("muted").style(
                "font-size:11.5px"
            )
            ui.label(f"изменён {relative_dt(lesson['updated_at'])}").classes("muted").style(
                "font-size:11.5px"
            )
        with ui.row().classes("row-actions gap-0"):
            ui.button(
                icon="visibility",
                on_click=lambda _e, lid=lesson["id"]: open_lesson_detail(
                    _service(), lid, on_changed=after_change
                ),
            ).props("flat round dense color=primary").tooltip("Открыть")
            ui.button(
                icon="edit",
                on_click=lambda _e, item=lesson: open_lesson_form(
                    _service(), item, on_saved=after_change
                ),
            ).props("flat round dense color=primary").tooltip("Изменить")
            ui.button(
                icon="delete_outline",
                on_click=lambda _e, item=lesson: open_delete_dialog(
                    _service(), item, on_deleted=after_change
                ),
            ).props("flat round dense color=negative").tooltip("Удалить")


def _select(state: dict, lesson_id: int, selected: bool) -> None:
    if selected:
        state["selected"].add(lesson_id)
    else:
        state["selected"].discard(lesson_id)


def _render_pager(pager, payload: dict, state: dict, render) -> None:
    pager.clear()
    total = payload["total"]
    first = state["offset"] + 1 if total else 0
    last = min(state["offset"] + PAGE_SIZE, total)
    pages = max(1, math.ceil(total / PAGE_SIZE))
    page = state["offset"] // PAGE_SIZE + 1
    with pager:
        ui.label(f"{first}–{last} из {total}").classes("muted").style("font-size:12.5px")
        with ui.row().classes("pager"):
            back = ui.button(icon="chevron_left").props("flat round dense")
            ui.label(f"{page} / {pages}").classes("muted num").style("font-size:12.5px")
            forward = ui.button(icon="chevron_right").props("flat round dense")
            back.set_enabled(state["offset"] > 0)
            forward.set_enabled(state["offset"] + PAGE_SIZE < total)

            async def go(delta: int) -> None:
                state["offset"] = max(0, state["offset"] + delta)
                state["selected"].clear()
                await render()

            back.on_click(lambda: go(-PAGE_SIZE))
            forward.on_click(lambda: go(PAGE_SIZE))


def _render_bulk(bulk, state: dict, service, after_change, render) -> None:
    bulk.clear()
    with bulk:
        if not state["selected"]:
            return
        count = len(state["selected"])
        ui.label(f"выбрано: {count}").classes("chip-soft chip-brand")

        async def delete_selected() -> None:
            with ui.dialog() as dialog, ui.card().classes("dialog-card").style(
                "max-width:520px"
            ):
                ui.label("Удалить выбранные уроки?").classes("dialog-title")
                ui.label(
                    f"Будут удалены уроки: {count}, вместе с историей правок."
                ).classes("panel-sub")
                with ui.row().classes("w-full justify-end gap-2").style("margin-top:10px"):
                    ui.button("Отмена", on_click=dialog.close).props("flat")
                    confirm = ui.button("Удалить").props("unelevated color=negative")

                    async def run() -> None:
                        confirm.props("loading")
                        errors = []
                        for lesson_id in list(state["selected"]):
                            try:
                                await _io(service.delete_lesson, lesson_id)
                            except Exception as error:  # noqa: BLE001
                                errors.append(str(error))
                        confirm.props(remove="loading")
                        dialog.close()
                        state["selected"].clear()
                        ui.notify(
                            f"Удалено уроков: {count - len(errors)}"
                            + (f", ошибок: {len(errors)}" if errors else ""),
                            type="positive" if not errors else "warning",
                        )
                        await render()

                    confirm.on_click(run)
            dialog.open()

        ui.button("Удалить выбранные", icon="delete_sweep", on_click=delete_selected).props(
            "flat color=negative dense"
        )


# ---------------------------------------------------------------- метки


@ui.page("/tags")
async def tags_page() -> None:
    service = _service()
    with shell("tags", "Метки", "Переименование и удаление сразу во всех уроках"):
        container = ui.column().classes("w-full gap-4")

        async def render() -> None:
            try:
                payload = await _io(service.tags)
                stats = await _io(service.stats)
            except Exception as error:  # noqa: BLE001
                container.clear()
                with container:
                    empty_state("error", "Метки недоступны", str(error))
                return
            container.clear()
            with container:
                with ui.element("div").classes(
                    "grid grid-cols-1 sm:grid-cols-3 gap-4 w-full stagger"
                ):
                    metric_card("sell", str(payload["total"]), "меток", "во всей памяти", "violet")
                    metric_card(
                        "local_offer",
                        str(stats["tags"]),
                        "разных написаний",
                        "регистр не создаёт дубль",
                        "cyan",
                    )
                    top = payload["tags"][0]["name"] if payload["tags"] else "—"
                    metric_card("trending_up", top, "самая частая", "по числу уроков", "green")
                with ui.element("div").classes("panel w-full"):
                    with ui.element("div").classes("panel-pad"):
                        with ui.row().classes("w-full items-center justify-between flex-wrap gap-3"):
                            panel_head("Все метки", "Нажмите на метку, чтобы открыть уроки")
                            filter_input = (
                                ui.input(placeholder="Найти метку…")
                                .props("outlined dense clearable")
                                .classes("w-64")
                            )
                        cards = ui.element("div").classes(
                            "grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3 w-full"
                        ).style("margin-top:14px")

                        def draw_cards(query: str = "") -> None:
                            cards.clear()
                            needle = query.strip().casefold()
                            with cards:
                                for item in payload["tags"]:
                                    if needle and needle not in item["name"].casefold():
                                        continue
                                    _tag_card(item, service, render, stats)
                            if not payload["tags"]:
                                empty_state(
                                    "sell",
                                    "Меток нет",
                                    "Метки появляются вместе с уроками.",
                                )

                        filter_input.on_value_change(
                            lambda event: draw_cards(event.value or "")
                        )
                        draw_cards()

        await render()


def _tag_card(item: dict, service, render, stats: dict) -> None:
    name = item["name"]
    with ui.element("div").classes("tag-card"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.element("span").classes("tag").style(tag_style(name)):
                ui.label(name)
            ui.label(str(item["count"])).classes("tag-card-count num")
        ui.label(
            f"{item['count']} из {stats['lessons']} уроков"
            if stats["lessons"]
            else "пока не используется"
        ).classes("muted").style("font-size:12px")
        with ui.row().classes("w-full items-center justify-between").style("margin-top:auto"):
            ui.button(
                "Уроки",
                icon="arrow_forward",
                on_click=lambda: ui.navigate.to(f"/lessons?tag={_quote(name)}"),
            ).props("flat dense color=primary")
            with ui.row().classes("gap-0"):
                ui.button(icon="edit", on_click=lambda: _rename_tag(service, name, render)).props(
                    "flat round dense color=primary"
                ).tooltip("Переименовать во всех уроках")
                ui.button(
                    icon="delete_outline",
                    on_click=lambda: _delete_tag(service, name, render),
                ).props("flat round dense color=negative").tooltip("Убрать метку из всех уроков")


def _rename_tag(service, name: str, render) -> None:
    with ui.dialog() as dialog, ui.card().classes("dialog-card").style("max-width:540px"):
        ui.label("Переименовать метку").classes("dialog-title")
        ui.label(
            f"«{name}» заменится во всех уроках. Векторы пересчитаются, "
            "прошлые версии останутся в истории."
        ).classes("panel-sub")
        new_name = ui.input("Новое имя", value=name).props("outlined dense autofocus").classes("w-full")
        error = ui.label("").classes("chip-bad").style(
            "display:none;padding:8px 10px;border-radius:9px;width:100%"
        )
        with ui.row().classes("w-full justify-end gap-2").style("margin-top:6px"):
            ui.button("Отмена", on_click=dialog.close).props("flat")
            save = ui.button("Переименовать").props("unelevated color=primary")

            async def run() -> None:
                value = (new_name.value or "").strip()
                if not value:
                    error.set_text("Имя не может быть пустым")
                    error.style("display:block")
                    return
                save.props("loading")
                try:
                    result = await service.rename_tag(name, value)
                except Exception as exc:  # noqa: BLE001
                    error.set_text(str(exc))
                    error.style("display:block")
                    return
                finally:
                    save.props(remove="loading")
                dialog.close()
                ui.notify(
                    f"Метка «{name}» → «{value}»: уроков {result['affected']}",
                    type="positive",
                )
                await render()

            save.on_click(run)
    dialog.open()


def _delete_tag(service, name: str, render) -> None:
    with ui.dialog() as dialog, ui.card().classes("dialog-card").style("max-width:540px"):
        ui.label("Убрать метку?").classes("dialog-title")
        ui.label(
            f"«{name}» исчезнет из всех уроков. Сами уроки останутся, "
            "векторы пересчитаются, история правок сохранится."
        ).classes("panel-sub")
        with ui.row().classes("w-full justify-end gap-2").style("margin-top:6px"):
            ui.button("Отмена", on_click=dialog.close).props("flat")
            confirm = ui.button("Убрать метку").props("unelevated color=negative")

            async def run() -> None:
                confirm.props("loading")
                try:
                    result = await service.delete_tag(name)
                except Exception as exc:  # noqa: BLE001
                    ui.notify(str(exc), type="negative")
                    return
                finally:
                    confirm.props(remove="loading")
                dialog.close()
                ui.notify(
                    f"Метка «{name}» убрана из уроков: {result['affected']}",
                    type="positive",
                )
                await render()

            confirm.on_click(run)
    dialog.open()


# ---------------------------------------------------------------- состояние


@ui.page("/status")
async def status_page() -> None:
    service = _service()
    try:
        stats = await _io(service.stats)
        tools = await ng_app.state.mcp_server.list_tools()
    except Exception as error:  # noqa: BLE001
        _page_error("Состояние недоступно", error)
        return
    status = await _embeddings_status(service)
    endpoint = f"http://127.0.0.1:{service.settings.port}/mcp"
    snippet = json.dumps(
        {
            "mcp": {
                "onesmcp-memory": {
                    "type": "remote",
                    "url": endpoint,
                }
            }
        },
        ensure_ascii=False,
        indent=2,
    )

    with shell("status", "Состояние", "Служба, база и звено расчёта — без догадок"):
        with ui.row().classes("w-full items-center justify-end gap-2"):
            ui.button(
                "Проверить связь",
                icon="sync",
                on_click=lambda: ui.navigate.reload(),
            ).props("outline color=primary")

        with ui.element("div").classes("grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-4 w-full stagger"):
            metric_card("menu_book", str(stats["lessons"]), "уроков", "в памяти", "cyan")
            metric_card("history", str(stats["revisions"]), "правок", "версии с датами", "violet")
            metric_card("database", human_bytes(stats["db_bytes"]), "база", "SQLite, WAL", "green")
            metric_card(
                "speed",
                str(status.get("latency_ms", "—")),
                "мс до вычислителя",
                "живая проверка /stats",
                "amber" if not status.get("reachable") else "green",
            )

        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-2 gap-4 w-full"):
            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    with ui.row().classes("w-full items-center justify-between"):
                        panel_head("Служба", "MCP и хранилище")
                        ui.label(f"v{__version__}").classes("chip-soft chip-brand")
                    with ui.column().classes("gap-0 w-full").style("margin-top:12px"):
                        _status_line("версия", __version__)
                        _status_line("MCP", "/mcp (streamable HTTP)")
                        _status_line("порт", str(service.settings.port))
                        _status_line("база", stats["db_path"])
                        _status_line("размер", human_bytes(stats["db_bytes"]))
                        _status_line("уроков", str(stats["lessons"]))
                        _status_line("правок в истории", str(stats["revisions"]))
                        _status_line("старейший", fmt_dt(stats.get("oldest_created_at")))
                        _status_line("свежий", fmt_dt(stats.get("newest_created_at")))

            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    with ui.row().classes("w-full items-center justify-between"):
                        panel_head("Вычислитель", "служба расчёта векторов")
                        _status_badge(bool(status.get("reachable")))
                    with ui.column().classes("gap-0 w-full").style("margin-top:12px"):
                        _status_line("адрес", str(status.get("url", "")))
                        _status_line("задержка", f"{status.get('latency_ms', '—')} мс")
                        _status_line("версия", str(status.get("version") or "—"))
                        _status_line("устройство", str(status.get("device") or "—"))
                        if status.get("model"):
                            _status_line("модель", str(status["model"]))
                    capabilities = status.get("capabilities") or []
                    with ui.row().classes("gap-1 flex-wrap").style("margin-top:10px"):
                        for capability in ("dense", "sparse", "colbert"):
                            ok = capability in capabilities
                            ui.label(capability if ok else f"{capability} нет").classes(
                                "chip-soft " + ("chip-ok" if ok else "chip-warn")
                            )
                    if not status.get("reachable"):
                        ui.label(str(status.get("error", ""))).classes("chip-warn").style(
                            "font-size:11.5px;padding:8px 10px;border-radius:10px;margin-top:10px"
                        )

        with ui.element("div").classes("panel w-full"):
            with ui.element("div").classes("panel-pad"):
                panel_head("Представления уроков", "что реально сохранено в базе")
                reps = stats["representations"]
                total = max(1, reps["lessons"])
                with ui.column().classes("w-full gap-3").style("margin-top:14px"):
                    for key, label in (
                        ("dense", "dense"),
                        ("sparse", "sparse"),
                        ("colbert", "ColBERT"),
                    ):
                        count = reps[key]
                        with ui.row().classes("w-full items-center gap-3 no-wrap"):
                            ui.label(label).classes("score-label")
                            with ui.element("div").classes("score-track col-grow"):
                                ui.element("div").classes("score-fill").style(
                                    f"width:{count / total * 100:.1f}%"
                                )
                            ui.label(f"{count} / {reps['lessons']}").classes(
                                "score-value num"
                            ).style("width:90px")
                _status_line("средняя длина ColBERT", f"{stats.get('avg_colbert_tokens', 0)} токенов")

        with ui.element("div").classes("grid grid-cols-1 xl:grid-cols-2 gap-4 w-full"):
            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    panel_head("Пределы поиска", "из настроек службы")
                    with ui.column().classes("gap-0 w-full").style("margin-top:12px"):
                        _status_line("ColBERT, токенов", str(stats["colbert_max_tokens"]))
                        _status_line("кандидатов", str(stats["candidate_limit"]))
                        _status_line("реранкер, вход", str(stats["rerank_limit"]))
                        _status_line("меток в базе", str(stats["tags"]))
                        _status_line("адрес MCP", endpoint)

            with ui.element("div").classes("panel"):
                with ui.element("div").classes("panel-pad"):
                    panel_head("Подключение агента", "готовый фрагмент opencode.json")
                    ui.label(snippet).classes("json-box").style("margin-top:12px")
                    with ui.row().classes("w-full justify-end").style("margin-top:8px"):
                        ui.button(
                            "Скопировать",
                            icon="content_copy",
                            on_click=lambda: (
                                ui.clipboard.write(snippet),
                                ui.notify("Фрагмент скопирован", type="positive"),
                            ),
                        ).props("flat color=primary dense")

        with ui.element("div").classes("panel w-full"):
            with ui.element("div").classes("panel-pad"):
                with ui.expansion(
                    "Памятка, которую видит агент", icon="psychology"
                ).classes("w-full"):
                    ui.label(INSTRUCTIONS).classes("field-text").style(
                        "background:var(--panel-soft);padding:14px 16px;"
                        "border-radius:12px;margin-top:8px"
                    )
                with ui.expansion(
                    f"Инструменты MCP · {len(tools)}", icon="extension"
                ).classes("w-full"):
                    with ui.column().classes("w-full gap-0").style("margin-top:8px"):
                        for tool in tools:
                            with ui.element("div").classes("status-line"):
                                with ui.column().classes("gap-0"):
                                    ui.label(tool.name).style("font-weight:650;font-size:13px")
                                    ui.label(tool.description or "").classes("muted").style(
                                        "font-size:12px;max-width:900px"
                                    )
