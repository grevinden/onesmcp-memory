"""Оформление панели: тема, оболочка, мелкие компоненты.

Стиль один на все страницы: тёмная навигация, светлое рабочее поле, акценты
бирюза/фиолет. Тёмная тема — тот же набор через ``body--dark`` Quasar,
поэтому переключатель не перерисовывает страницу.
"""
from __future__ import annotations

import html
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta

from nicegui import ui

from . import __version__

NAV = (
    ("overview", "/", "Обзор", "space_dashboard"),
    ("search", "/search", "Поиск", "manage_search"),
    ("lessons", "/lessons", "Уроки", "menu_book"),
    ("tags", "/tags", "Метки", "sell"),
    ("status", "/status", "Состояние", "monitor_heart"),
)

CSS = """
:root {
  --bg: #f2f6fc;
  --panel: #ffffff;
  --panel-soft: #f7fafd;
  --ink: #0b1a2f;
  --muted: #66788f;
  --line: #e2eaf5;
  --brand: #0e7490;
  --brand2: #7c3aed;
  --ok: #059669;
  --warn: #d97706;
  --bad: #dc2626;
  --shadow: 0 10px 30px rgba(15, 40, 80, .07);
  --header-h: 66px;
}
body.body--dark {
  --bg: #070f1e;
  --panel: #0d182b;
  --panel-soft: #111f36;
  --ink: #e9effb;
  --muted: #93a6c0;
  --line: #1d2d49;
  --shadow: 0 12px 32px rgba(0, 0, 0, .38);
}
body {
  background:
    radial-gradient(1100px 520px at 12% -10%, rgba(14, 116, 144, .11), transparent 60%),
    radial-gradient(900px 480px at 100% 0%, rgba(124, 58, 237, .09), transparent 55%),
    var(--bg) !important;
  color: var(--ink) !important;
  font-family: "Inter", "Segoe UI", "SF Pro Text", system-ui, -apple-system, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.nicegui-content { padding: 0 !important; }
.num { font-variant-numeric: tabular-nums; }
.muted { color: var(--muted); }

.q-header.app-header {
  background: color-mix(in srgb, var(--panel) 92%, transparent) !important;
  color: var(--ink) !important;
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(14px);
  box-shadow: none;
  padding: 0 !important;
}
.header-row { width: 100%; height: var(--header-h); padding: 0 22px; gap: 14px; }
.crumb { font-size: 13px; font-weight: 600; color: var(--muted); letter-spacing: .02em; }
.header-search { width: 330px; }
.header-search .q-field__control { border-radius: 11px; }
.status-pill {
  display: inline-flex; align-items: center; gap: 8px; padding: 5px 12px;
  border-radius: 999px; font-size: 12.5px; font-weight: 600;
  background: rgba(5, 150, 105, .10); color: var(--ok);
  border: 1px solid rgba(5, 150, 105, .22);
}
.status-pill .dot { width: 7px; height: 7px; border-radius: 50%; background: var(--ok);
  box-shadow: 0 0 0 4px rgba(5, 150, 105, .12); animation: pulse 2.6s infinite; }
@keyframes pulse { 50% { box-shadow: 0 0 0 7px rgba(5, 150, 105, .05); } }

.q-drawer__content.app-drawer {
  background: linear-gradient(180deg, #0a1526 0%, #0d1b30 55%, #101f38 100%) !important;
  color: #dbe7f7;
  display: flex;
  flex-direction: column;
  padding: 0;
}
.app-drawer .q-drawer__content { display: flex; flex-direction: column; }
.brand { display: flex; align-items: center; gap: 12px; padding: 20px 20px 12px; }
.brand-tile {
  width: 40px; height: 40px; border-radius: 13px; display: grid; place-items: center;
  background: linear-gradient(135deg, #22d3ee, #7c3aed);
  color: #05131f; box-shadow: 0 10px 24px rgba(34, 211, 238, .33);
}
.brand-title { color: #f2f7ff; font-weight: 750; font-size: 15px; line-height: 1.15; letter-spacing: -.01em; }
.brand-sub { color: #7f95b2; font-size: 11.5px; letter-spacing: .06em; text-transform: uppercase; }
.nav-wrap { padding: 10px 0 6px; }
.nav-item {
  display: flex; align-items: center; gap: 12px; padding: 10px 14px; margin: 3px 12px;
  border-radius: 12px; color: #9fb2ca; cursor: pointer; font-weight: 550; font-size: 14px;
  transition: background .16s ease, color .16s ease, transform .16s ease;
  border: 1px solid transparent;
}
.nav-item:hover { background: rgba(255, 255, 255, .06); color: #ffffff; transform: translateX(2px); }
.nav-item.active {
  color: #ffffff;
  background: linear-gradient(90deg, rgba(34, 211, 238, .16), rgba(124, 58, 237, .10));
  border-color: rgba(34, 211, 238, .28);
}
.nav-item .q-icon { font-size: 20px; color: #7f95b2; transition: color .16s ease; }
.nav-item.active .q-icon, .nav-item:hover .q-icon { color: #22d3ee; }
.drawer-foot { margin-top: auto; padding: 14px 16px 18px; }
.mcp-card {
  border: 1px solid rgba(126, 155, 190, .18); border-radius: 14px; padding: 12px 14px;
  background: rgba(255, 255, 255, .035);
}
.mcp-label { color: #7f95b2; font-size: 10.5px; letter-spacing: .10em; text-transform: uppercase; }
.mcp-endpoint { color: #cfe3f8; font-family: "Cascadia Code", Consolas, monospace; font-size: 12px; }
.mcp-state { display: inline-flex; align-items: center; gap: 6px; color: #67e8b9; font-size: 11.5px; font-weight: 600; }
.mcp-state .dot { width: 6px; height: 6px; border-radius: 50%; background: #34d399; box-shadow: 0 0 8px #34d399; }
.avatar-chip {
  width: 34px; height: 34px; border-radius: 10px; display: grid; place-items: center;
  background: linear-gradient(135deg, rgba(6, 182, 212, .18), rgba(124, 58, 237, .18));
  color: #0e7490; border: 1px solid var(--line);
}

.page-content { width: 100%; max-width: 1480px; margin: 0 auto; padding: 30px 34px 80px; gap: 22px; }
.page-head { width: 100%; align-items: flex-end; }
.page-title { font-size: 30px; font-weight: 780; letter-spacing: -.025em; line-height: 1.12; }
.page-subtitle { color: var(--muted); font-size: 14.5px; }
.eyebrow { color: var(--brand); font-size: 11.5px; font-weight: 700; letter-spacing: .12em; text-transform: uppercase; }

.panel {
  background: var(--panel); border: 1px solid var(--line); border-radius: 18px;
  box-shadow: var(--shadow); overflow: hidden;
}
.panel-pad { padding: 20px 22px; }
.panel-title { font-size: 15px; font-weight: 700; letter-spacing: -.01em; }
.panel-sub { color: var(--muted); font-size: 12.5px; }
.panel-head { display: flex; align-items: center; justify-content: space-between; gap: 12px; }

.metric-card {
  position: relative; overflow: hidden; display: flex; gap: 14px; align-items: flex-start;
  background: var(--panel); border: 1px solid var(--line); border-radius: 18px;
  padding: 18px 18px 16px; box-shadow: var(--shadow);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
.metric-card:hover { transform: translateY(-2px); box-shadow: 0 16px 36px rgba(15, 40, 80, .11); }
.metric-icon { width: 44px; height: 44px; border-radius: 13px; display: grid; place-items: center; flex: none; }
.metric-value { font-size: 29px; font-weight: 780; letter-spacing: -.03em; line-height: 1.1; }
.metric-label { font-size: 12.5px; color: var(--muted); font-weight: 550; }
.metric-note { font-size: 11.5px; color: var(--muted); opacity: .9; }
.tone-cyan .metric-icon { background: rgba(6, 182, 212, .13); color: #0891b2; }
.tone-violet .metric-icon { background: rgba(124, 58, 237, .12); color: #7c3aed; }
.tone-green .metric-icon { background: rgba(5, 150, 105, .12); color: #059669; }
.tone-amber .metric-icon { background: rgba(217, 119, 6, .13); color: #d97706; }

.fade-in { animation: rise .45s ease both; }
.stagger > * { animation: rise .5s ease both; }
.stagger > *:nth-child(2) { animation-delay: .04s; }
.stagger > *:nth-child(3) { animation-delay: .08s; }
.stagger > *:nth-child(4) { animation-delay: .12s; }
.stagger > *:nth-child(5) { animation-delay: .16s; }
@keyframes rise { from { opacity: 0; transform: translateY(9px); } to { opacity: 1; transform: none; } }

.tag {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 10px;
  border-radius: 999px; font-size: 11.5px; font-weight: 650; line-height: 1.5;
  border: 1px solid transparent; white-space: nowrap;
}
.tag.clickable { cursor: pointer; transition: transform .12s ease, filter .12s ease; }
.tag.clickable:hover { transform: translateY(-1px); filter: brightness(.97); }
.tag-count { opacity: .65; font-weight: 700; }

.chip-soft {
  display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 9px;
  font-size: 11.5px; font-weight: 650; border: 1px solid var(--line);
  background: var(--panel-soft); color: var(--muted);
}
.chip-ok { color: var(--ok); border-color: rgba(5, 150, 105, .25); background: rgba(5, 150, 105, .08); }
.chip-warn { color: var(--warn); border-color: rgba(217, 119, 6, .28); background: rgba(217, 119, 6, .09); }
.chip-bad { color: var(--bad); border-color: rgba(220, 38, 38, .25); background: rgba(220, 38, 38, .08); }
.chip-brand { color: var(--brand); border-color: rgba(14, 116, 144, .24); background: rgba(14, 116, 144, .08); }

.score-track { height: 6px; border-radius: 999px; background: rgba(120, 141, 172, .17); overflow: hidden; }
.score-fill { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #06b6d4, #7c3aed); }
.score-label { width: 64px; color: var(--muted); font-size: 11.5px; font-weight: 650; }
.score-value { width: 58px; text-align: right; font-size: 11.5px; font-weight: 650; }

.result-card {
  border: 1px solid var(--line); border-radius: 16px; background: var(--panel);
  padding: 18px 20px; transition: border-color .16s ease, transform .16s ease, box-shadow .16s ease;
  cursor: pointer;
}
.result-card:hover { border-color: rgba(14, 116, 144, .45); transform: translateY(-1px); box-shadow: 0 12px 26px rgba(15, 40, 80, .08); }
.rank-badge {
  width: 30px; height: 30px; border-radius: 10px; display: grid; place-items: center;
  font-weight: 750; font-size: 13px; background: rgba(14, 116, 144, .10); color: var(--brand);
  border: 1px solid rgba(14, 116, 144, .18); flex: none;
}
.rank-badge.top { background: linear-gradient(135deg, #06b6d4, #7c3aed); color: #fff; border: none;
  box-shadow: 0 8px 18px rgba(34, 211, 238, .28); }

.hero {
  position: relative; overflow: hidden; border-radius: 22px; padding: 26px 28px;
  background: linear-gradient(120deg, rgba(14, 116, 144, .10), rgba(124, 58, 237, .08)), var(--panel);
  border: 1px solid var(--line); box-shadow: var(--shadow);
}
.hero::after {
  content: ""; position: absolute; right: -80px; top: -120px; width: 320px; height: 320px;
  background: radial-gradient(circle, rgba(34, 211, 238, .20), transparent 65%); pointer-events: none;
}
.hero-title { font-size: 25px; font-weight: 780; letter-spacing: -.02em; }
.hero-text { color: var(--muted); font-size: 14px; max-width: 640px; }

.empty {
  display: flex; flex-direction: column; align-items: center; gap: 8px; padding: 44px 20px;
  color: var(--muted); text-align: center;
}
.empty .q-icon { font-size: 44px; opacity: .55; }

.q-table__card { background: transparent !important; box-shadow: none !important; }
.q-table thead tr { background: var(--panel-soft); }
.q-table thead th { color: var(--muted) !important; font-size: 11.5px !important; font-weight: 700 !important;
  letter-spacing: .06em; text-transform: uppercase; }
.q-table tbody td { color: var(--ink) !important; font-size: 13.5px; border-color: var(--line) !important; }
.q-table tbody tr:hover { background: var(--panel-soft) !important; }
.q-table__bottom { border-color: var(--line) !important; color: var(--muted); }

.q-field--outlined .q-field__control, .q-field--filled .q-field__control {
  border-radius: 11px; background: var(--panel-soft);
}
.q-field--outlined .q-field__control:before { border-color: var(--line); }
.q-field__native, .q-field__input, .q-field__label { color: var(--ink); }
.q-menu, .q-dialog .q-card { background: var(--panel); color: var(--ink); }
.q-dialog .q-card { border-radius: 18px; }
.q-expansion-item { border-color: var(--line) !important; }
.q-separator { background: var(--line) !important; }

.json-box {
  background: #081120; color: #c9e3ff; border-radius: 12px; padding: 14px 16px;
  font-family: "Cascadia Code", Consolas, monospace; font-size: 12px; line-height: 1.55;
  overflow: auto; max-height: 360px; white-space: pre;
}
.timeline-dot { width: 9px; height: 9px; border-radius: 50%; background: var(--brand); flex: none;
  box-shadow: 0 0 0 4px rgba(14, 116, 144, .12); margin-top: 7px; }
.timeline-line { width: 1px; background: var(--line); flex: 1; margin: 4px auto; }

.dialog-card {
  width: 860px; max-width: 96vw; max-height: 88vh; overflow-y: auto;
  padding: 22px 24px; gap: 14px;
}
.dialog-title { font-size: 21px; font-weight: 760; letter-spacing: -.02em; line-height: 1.2; }
.field-label { font-size: 10.5px; letter-spacing: .09em; text-transform: uppercase;
  color: var(--muted); font-weight: 700; }
.field-text { font-size: 13.5px; line-height: 1.58; white-space: pre-wrap; }
.field-strong { font-size: 15px; font-weight: 570; }
.source-link { font-size: 13.5px; font-weight: 560; color: var(--brand);
  text-decoration: none; overflow-wrap: anywhere; }
.source-link:hover { text-decoration: underline; }
.source-url { font-size: 11.5px; color: var(--muted); overflow-wrap: anywhere; }

.search-panel {
  background: linear-gradient(120deg, rgba(14, 116, 144, .07), rgba(124, 58, 237, .05)), var(--panel);
  border: 1px solid var(--line); border-radius: 18px; box-shadow: var(--shadow);
  padding: 18px 20px;
}
.search-input .q-field__control { border-radius: 13px; background: var(--panel); }
.search-input .q-field__native { font-size: 16.5px; font-weight: 520; }
.example-chip { cursor: pointer; transition: transform .12s ease, border-color .12s ease; }
.example-chip:hover { transform: translateY(-1px); border-color: rgba(14, 116, 144, .4); }

.result-metrics { min-width: 240px; max-width: 280px; }
.result-card .clamp { display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical;
  overflow: hidden; }
.score-row { display: flex; align-items: center; gap: 8px; width: 100%; }
.score-track { flex: 1; }

.lesson-row {
  display: flex; align-items: center; gap: 14px; width: 100%;
  padding: 14px 20px; border-top: 1px solid var(--line);
  transition: background .14s ease;
}
.lesson-row:hover { background: var(--panel-soft); }
.lesson-title { font-weight: 650; font-size: 13.5px; line-height: 1.3; }
.lesson-snippet { color: var(--muted); font-size: 12px; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; max-width: 620px; }
.row-actions { opacity: .55; transition: opacity .14s ease; }
.lesson-row:hover .row-actions { opacity: 1; }
.pager { display: flex; align-items: center; gap: 6px; }

.tag-card {
  border: 1px solid var(--line); border-radius: 16px; background: var(--panel);
  padding: 16px 17px; box-shadow: var(--shadow);
  transition: transform .16s ease, border-color .16s ease;
  display: flex; flex-direction: column; gap: 10px;
}
.tag-card:hover { transform: translateY(-2px); border-color: rgba(14, 116, 144, .35); }
.tag-card-count { font-size: 24px; font-weight: 760; letter-spacing: -.03em; }

.mode-chip { font-family: "Cascadia Code", Consolas, monospace; font-size: 11.5px; }
.status-line { display: flex; align-items: center; justify-content: space-between;
  gap: 14px; padding: 10px 0; border-bottom: 1px dashed var(--line); }
.status-line:last-child { border-bottom: none; }
.status-key { color: var(--muted); font-size: 12.5px; }
.status-value { font-size: 12.5px; font-weight: 600; text-align: right; word-break: break-word; }

@media (max-width: 900px) {
  .result-metrics { min-width: 100%; max-width: 100%; }
  .lesson-row { flex-wrap: wrap; }
  .lesson-snippet { max-width: 100%; }
}

::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: rgba(120, 141, 172, .30); border-radius: 999px; border: 2px solid transparent; background-clip: content-box; }
::-webkit-scrollbar-thumb:hover { background: rgba(120, 141, 172, .50); background-clip: content-box; }

@media (max-width: 700px) {
  .page-content { padding: 20px 16px 64px; }
  .page-title { font-size: 24px; }
  .header-row { padding: 0 12px; }
  .header-search { display: none; }
}
"""


def install_theme() -> None:
    ui.add_head_html(f"<style>{CSS}</style>")
    ui.colors(
        primary="#0e7490",
        secondary="#7c3aed",
        accent="#06b6d4",
        positive="#059669",
        negative="#dc2626",
        warning="#d97706",
        info="#0891b2",
    )


@contextmanager
def shell(
    active: str,
    title: str,
    subtitle: str = "",
    actions: Callable[[], None] | None = None,
) -> Iterator[None]:
    """Общая оболочка: навигация, шапка, заголовок страницы."""
    install_theme()
    dark = ui.dark_mode(value=_dark_preference())

    with ui.left_drawer(value=None).classes("app-drawer").props("width=264") as drawer:
        with ui.element("div").classes("brand"):
            with ui.element("div").classes("brand-tile"):
                ui.icon("hub", size="22px")
            with ui.column().classes("gap-0"):
                ui.label("Память агента").classes("brand-title")
                ui.label("one-s-mcp").classes("brand-sub")
        with ui.element("div").classes("nav-wrap"):
            for key, path, label, icon in NAV:
                classes = "nav-item" + (" active" if key == active else "")
                item = ui.element("div").classes(classes)
                with item:
                    ui.icon(icon)
                    ui.label(label)
                item.on("click", lambda _e, p=path: ui.navigate.to(p))
        with ui.element("div").classes("drawer-foot"):
            with ui.element("div").classes("mcp-card"):
                ui.label("MCP-сервер").classes("mcp-label")
                ui.label("/mcp").classes("mcp-endpoint")
                ui.label(f"версия {__version__}").classes("mcp-label").style("margin-top:4px")
                with ui.element("span").classes("mcp-state").style("margin-top:8px"):
                    ui.element("span").classes("dot")
                    ui.label("подключён")

    with ui.header(fixed=True).classes("app-header"):
        with ui.row().classes("header-row items-center"):
            ui.button(icon="menu", on_click=drawer.toggle).props("flat round dense").classes("menu-btn")
            ui.label("one-s-mcp" if active == "overview" else {
                key: label for key, _p, label, _i in NAV
            }[active]).classes("crumb")

            search = ui.input(placeholder="Поиск по урокам…").props("outlined dense hide-bottom-space").classes("header-search")
            search.on("keydown.enter", lambda _e: _go_search(search.value))

            ui.space()
            with ui.element("span").classes("status-pill"):
                ui.element("span").classes("dot")
                ui.label("онлайн")
            theme_button = ui.button(
                icon="light_mode" if dark.value else "dark_mode",
                on_click=lambda: _toggle_theme(dark, theme_button),
            ).props("flat round dense color=primary")
            _sync_theme_button(dark, theme_button)
            with ui.element("div").classes("avatar-chip"):
                ui.icon("person", size="18px")

    with ui.column().classes("page-content"):
        with ui.row().classes("page-head justify-between"):
            with ui.column().classes("gap-1"):
                ui.label(title).classes("page-title")
                if subtitle:
                    ui.label(subtitle).classes("page-subtitle")
            if actions is not None:
                with ui.row().classes("items-center gap-2"):
                    actions()
        yield


def _go_search(value: str | None) -> None:
    query = (value or "").strip()
    if query:
        ui.navigate.to("/search?q=" + _quote(query))
    else:
        ui.navigate.to("/search")


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def _toggle_theme(dark, button) -> None:
    dark.toggle()
    _sync_theme_button(dark, button)
    # Выбор темы переживает переход по страницам и перезапуск службы: cookie
    # читается при построении каждой страницы, localStorage тут не нужен.
    ui.run_javascript(
        "document.cookie = 'dark_mode="
        + ("1" if dark.value else "0")
        + ";path=/;max-age=31536000;SameSite=Lax'"
    )


def _sync_theme_button(dark, button) -> None:
    button.props(f"icon={'light_mode' if dark.value else 'dark_mode'}")
    button.tooltip("Светлая тема" if dark.value else "Тёмная тема")


def _dark_preference() -> bool:
    """Тёмная тема включена? Ответ хранится в cookie браузера."""
    request = ui.context.client.request
    return bool(request is not None and request.cookies.get("dark_mode") == "1")


def metric_card(icon: str, value: str, label: str, note: str = "", tone: str = "cyan") -> None:
    with ui.element("div").classes(f"metric-card tone-{tone}"):
        with ui.element("div").classes("metric-icon"):
            ui.icon(icon, size="24px")
        with ui.column().classes("gap-0"):
            ui.label(value).classes("metric-value num")
            ui.label(label).classes("metric-label")
            if note:
                ui.label(note).classes("metric-note")


def panel_head(title: str, subtitle: str = "") -> None:
    with ui.element("div").classes("panel-head"), ui.column().classes("gap-0"):
        ui.label(title).classes("panel-title")
        if subtitle:
            ui.label(subtitle).classes("panel-sub")


def empty_state(icon: str, title: str, text: str) -> None:
    with ui.element("div").classes("empty"):
        ui.icon(icon)
        ui.label(title).style("font-weight:650;color:var(--ink)")
        ui.label(text).style("font-size:13px")


def tag_style(name: str) -> str:
    hue = sum(ord(char) for char in name) % 360
    return (
        f"background:hsl({hue} 72% 93%);color:hsl({hue} 62% 28%);"
        f"border-color:hsl({hue} 62% 84%)"
    )


def tag(name: str, *, count: int | None = None, clickable: bool = False) -> None:
    with ui.element("span").classes("tag clickable" if clickable else "tag").style(tag_style(name)):
        ui.label(name)
        if count is not None:
            ui.label(str(count)).classes("tag-count")


def fmt_dt(value: str | None, *, empty: str = "—") -> str:
    if not value:
        return empty
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    return moment.strftime("%d.%m.%Y %H:%M")


def relative_dt(value: str | None) -> str:
    if not value:
        return "—"
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        return value
    if moment.tzinfo is not None:
        moment = moment.astimezone()
    now = datetime.now(moment.tzinfo) if moment.tzinfo else datetime.now()
    delta = now - moment
    if delta < timedelta(minutes=1):
        return "только что"
    if delta < timedelta(hours=1):
        return f"{int(delta.total_seconds() // 60)} мин назад"
    if moment.date() == now.date():
        return f"сегодня, {moment:%H:%M}"
    if moment.date() == (now - timedelta(days=1)).date():
        return f"вчера, {moment:%H:%M}"
    return moment.strftime("%d.%m.%Y")


def human_bytes(value: float | None) -> str:
    size = float(value or 0)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.1f} {unit}" if unit != "Б" else f"{int(size)} Б"
        size /= 1024
    return f"{size:.1f} ГБ"


def escape(value: object) -> str:
    return html.escape(str(value))
