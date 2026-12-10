"""Диалоги панели: форма урока, карточка с историей, удаление, импорт, экспорт.

Диалог не знает, на какой странице его открыли: он получает службу памяти и
колбэк «данные изменились». Это позволяет держать одну форму для обзора,
поиска и списка уроков.
"""
from __future__ import annotations

import json
from datetime import date

from nicegui import run as ng_run
from nicegui import ui

from .ui_theme import fmt_dt, human_bytes, relative_dt, tag_style


def _quote(value: str) -> str:
    from urllib.parse import quote

    return quote(value, safe="")


def _error_line() -> ui.label:
    label = ui.label("").classes("chip-bad").style(
        "display:none;font-size:12.5px;padding:9px 12px;border-radius:10px;width:100%"
    )
    return label


def _show_error(label: ui.label, message: str) -> None:
    label.set_text(message)
    label.style("display:block")


async def _changed(callback) -> None:
    if callback is None:
        return
    result = callback()
    if hasattr(result, "__await__"):
        await result


def open_lesson_form(service, lesson: dict | None = None, *, on_saved=None) -> None:
    """Создать или исправить урок. Все поля видны сразу: это не мастер."""
    editing = lesson is not None
    tags = [item["name"] for item in service.tags()["tags"]]
    with ui.dialog() as dialog, ui.card().classes("dialog-card"):
        with ui.row().classes("w-full items-start justify-between no-wrap"):
            with ui.column().classes("gap-0"):
                ui.label(f"Урок #{lesson['id']}" if editing else "Новый урок").classes("eyebrow")
                ui.label("Исправить урок" if editing else "Добавить урок").classes("dialog-title")
                ui.label(
                    "Правка сохраняет прошлую версию в истории — её видно с датой."
                    if editing
                    else "Минимум — заголовок и вывод. Остальное помогает агенту понять контекст."
                ).classes("panel-sub")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")

        ui.separator()

        title_input = (
            ui.input("Заголовок", value=(lesson or {}).get("title", ""))
            .props("outlined dense counter maxlength=300")
            .classes("w-full")
        )
        lesson_input = (
            ui.textarea("Вывод (чему научились)", value=(lesson or {}).get("lesson", ""))
            .props("outlined autogrow counter maxlength=4000")
            .classes("w-full")
        )
        with ui.row().classes("w-full no-wrap items-start gap-4"):
            with ui.tabs().props("vertical dense no-caps").classes("shrink-0") as detail_tabs:
                situation_tab = ui.tab("Ситуация", icon="help_outline")
                action_tab = ui.tab("Действие", icon="construction")
                outcome_tab = ui.tab("Результат", icon="flag")
            with ui.tab_panels(detail_tabs, value=situation_tab).classes("col-grow"):
                with ui.tab_panel(situation_tab):
                    situation_input = (
                        ui.textarea("Ситуация", value=(lesson or {}).get("situation", ""))
                        .props("outlined autogrow")
                        .classes("w-full")
                    )
                with ui.tab_panel(action_tab):
                    action_input = (
                        ui.textarea("Действие", value=(lesson or {}).get("action", ""))
                        .props("outlined autogrow")
                        .classes("w-full")
                    )
                with ui.tab_panel(outcome_tab):
                    outcome_input = (
                        ui.textarea("Результат", value=(lesson or {}).get("outcome", ""))
                        .props("outlined autogrow")
                        .classes("w-full")
                    )
        tags_select = (
            ui.select(
                tags,
                label="Метки",
                value=list((lesson or {}).get("tags", [])),
                multiple=True,
                with_input=True,
                new_value_mode="add-unique",
            )
            .props("outlined dense use-chips")
            .classes("w-full")
        )
        ui.label("Новую метку подтвердите Enter — без этого она не добавится").classes(
            "muted"
        ).style("font-size:11px;margin-top:-6px")

        with ui.row().classes("items-center gap-2").style("margin-top:2px"):
            ui.label("Ссылки").classes("field-label")
            ui.label(
                "связанные интернет-ресурсы — адрес и короткое описание"
            ).classes("muted").style("font-size:11.5px")
        links_box = ui.column().classes("w-full gap-2")
        links_rows: list[dict[str, ui.input]] = []

        def add_link_row(url: str = "", description: str = "") -> None:
            with links_box:
                holder = ui.row().classes("w-full gap-2 no-wrap items-center")
                with holder:
                    url_input = (
                        ui.input("Адрес", value=url)
                        .props("outlined dense maxlength=2000")
                        .classes("col-grow")
                    )
                    description_input = (
                        ui.input("Описание", value=description)
                        .props("outlined dense maxlength=500")
                        .classes("w-56")
                    )
                    entry = {"url": url_input, "description": description_input}
                    links_rows.append(entry)

                    def remove() -> None:
                        if entry in links_rows:
                            links_rows.remove(entry)
                        holder.delete()

                    ui.button(icon="close", on_click=remove).props(
                        "flat round dense"
                    ).tooltip("Убрать ссылку")

        for link in (lesson or {}).get("links", []):
            add_link_row(link.get("url", ""), link.get("description", ""))
        ui.button("Добавить ссылку", icon="add_link", on_click=lambda: add_link_row()).props(
            "flat dense color=primary"
        )

        error = _error_line()

        with ui.row().classes("w-full justify-end gap-2").style("margin-top:6px"):
            ui.button("Отмена", on_click=dialog.close).props("flat")
            save_button = ui.button("Сохранить", icon="save").props("unelevated color=primary")

        async def save() -> None:
            title = (title_input.value or "").strip()
            body = (lesson_input.value or "").strip()
            if not title:
                _show_error(error, "Заголовок обязателен.")
                return
            if not body:
                _show_error(error, "Вывод обязателен: именно его ищет агент.")
                return
            error.style("display:none")
            save_button.props("loading")
            values = {
                "title": title,
                "lesson": body,
                "situation": (situation_input.value or "").strip(),
                "action": (action_input.value or "").strip(),
                "outcome": (outcome_input.value or "").strip(),
                "tags": list(tags_select.value or []),
                "links": [
                    {
                        "url": (entry["url"].value or "").strip(),
                        "description": (entry["description"].value or "").strip(),
                    }
                    for entry in links_rows
                    if (entry["url"].value or "").strip()
                ],
            }
            try:
                if editing:
                    result = await service.update_lesson(lesson["id"], **values)
                else:
                    result = await service.add_lesson(**values)
            except Exception as exc:  # noqa: BLE001 — причина показывается человеку
                _show_error(error, str(exc))
                ui.notify("Урок не сохранён", type="negative")
                return
            finally:
                save_button.props(remove="loading")
            if result.get("duplicate"):
                ui.notify(
                    f"Такой урок уже есть: #{result['id']}. Дубль не создан.",
                    type="warning",
                )
            elif result.get("unchanged"):
                ui.notify("Изменений нет — версия не создана", type="info")
            elif editing:
                ui.notify(
                    f"Урок #{lesson['id']} обновлён, прошлая версия в истории",
                    type="positive",
                )
            else:
                ui.notify(f"Урок #{result['id']} сохранён", type="positive")
            dialog.close()
            await _changed(on_saved)

        save_button.on_click(save)
    dialog.open()


async def open_lesson_detail(service, lesson_id: int, *, on_changed=None) -> None:
    """Карточка урока: поля, метаданные, история версий и действия."""
    try:
        payload = await ng_run.io_bound(service.get_lesson, lesson_id, include_history=True)
    except Exception as exc:  # noqa: BLE001
        ui.notify(str(exc), type="negative")
        return

    revisions = payload.get("revisions") or []
    with ui.dialog() as dialog, ui.card().classes("dialog-card"):
        with ui.row().classes("w-full items-start justify-between no-wrap"):
            with ui.column().classes("gap-1"):
                with ui.row().classes("items-center gap-2"):
                    ui.label(f"#{payload['id']}").classes("rank-badge")
                    for name in payload["tags"]:
                        ui.label(name).classes("tag").style(tag_style(name))
                ui.label(payload["title"]).classes("dialog-title")
                ui.label(
                    f"Создан {fmt_dt(payload['created_at'])} · "
                    f"изменён {relative_dt(payload['updated_at'])}"
                ).classes("panel-sub")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")

        ui.separator()

        _detail_field("Вывод", payload["lesson"], strong=True)
        for key, title in (
            ("situation", "Ситуация"),
            ("action", "Действие"),
            ("outcome", "Результат"),
        ):
            if payload.get(key):
                _detail_field(title, payload[key])
        _links_block(payload.get("links") or [])

        with ui.row().classes("w-full gap-4 items-center").style("margin-top:6px"):
            ui.label(f"создан: {fmt_dt(payload['created_at'])}").classes("muted").style("font-size:12px")
            ui.label(f"изменён: {fmt_dt(payload['updated_at'])}").classes("muted").style("font-size:12px")
            ui.label(f"версий в истории: {len(revisions)}").classes("chip-soft")

        if revisions:
            with ui.expansion(
                f"История правок · {len(revisions)}", icon="history"
            ).classes("w-full").style("margin-top:8px"):
                with ui.column().classes("w-full gap-2"):
                    with ui.row().classes("w-full no-wrap gap-3 items-start"):
                        ui.element("div").classes("timeline-dot")
                        with ui.column().classes("gap-0"):
                            ui.label("Текущая версия").style("font-weight:650")
                            ui.label(f"изменён {fmt_dt(payload['updated_at'])}").classes("muted").style(
                                "font-size:12px"
                            )
                    for revision in revisions:
                        with ui.row().classes("w-full no-wrap gap-3 items-start"):
                            ui.element("div").classes("timeline-dot").style("background:var(--muted);box-shadow:none")
                            with ui.column().classes("gap-0 col-grow"):
                                ui.label(
                                    f"Версия до правки {fmt_dt(revision['archived_at'])}"
                                ).style("font-weight:600;font-size:13px")
                                ui.label(
                                    f"создана {fmt_dt(revision['created_at'])} · "
                                    f"изменена {fmt_dt(revision['updated_at'])}"
                                ).classes("muted").style("font-size:11.5px")
                                if revision["title"] != payload["title"]:
                                    ui.label(f"Заголовок: {revision['title']}").style("font-size:12.5px")
                                with ui.expansion("Показать версию").classes("w-full").style(
                                    "font-size:12.5px"
                                ):
                                    _revision_body(revision)
                    ui.label(
                        "Версии различаются датами, а не номерами: видно, когда урок "
                        "создан и когда каждая правка заменила прошлую."
                    ).classes("muted").style("font-size:11.5px")

        ui.separator()

        async def delete() -> None:
            dialog.close()
            open_delete_dialog(service, payload, on_deleted=on_changed)

        with ui.row().classes("w-full justify-between items-center"):
            ui.button(
                "Удалить",
                icon="delete_outline",
                on_click=delete,
            ).props("flat color=negative")
            with ui.row().classes("gap-2"):
                ui.button(
                    "Похожие",
                    icon="travel_explore",
                    on_click=lambda: ui.navigate.to(
                        "/search?q=" + _quote(payload["title"])
                    ),
                ).props("outline color=primary")
                ui.button(
                    "Изменить",
                    icon="edit",
                    on_click=lambda: (
                        dialog.close(),
                        open_lesson_form(service, payload, on_saved=on_changed),
                    ),
                ).props("unelevated color=primary")
    dialog.open()


def _detail_field(title: str, value: str, *, strong: bool = False) -> None:
    with ui.column().classes("gap-1 w-full"):
        ui.label(title).classes("field-label")
        ui.label(value).classes("field-text" + (" field-strong" if strong else ""))


def _revision_body(revision: dict) -> None:
    for key, title in (
        ("lesson", "Вывод"),
        ("situation", "Ситуация"),
        ("action", "Действие"),
        ("outcome", "Результат"),
    ):
        if revision.get(key):
            with ui.column().classes("gap-0 w-full"):
                ui.label(title).classes("field-label")
                ui.label(revision[key]).classes("field-text")
    _links_block(revision.get("links") or [])


def _links_block(links: list[dict]) -> None:
    """Связанные интернет-ресурсы: описание — ссылкой, адрес — подписью."""
    if not links:
        return
    with ui.column().classes("gap-1 w-full"):
        ui.label("Ссылки").classes("field-label")
        for link in links:
            url = str(link.get("url") or "")
            description = str(link.get("description") or "")
            with ui.row().classes("w-full no-wrap items-start gap-2"):
                ui.icon("link").style(
                    "font-size:16px;color:var(--muted);margin-top:2px"
                )
                with ui.column().classes("gap-0"):
                    ui.link(description or url, url, new_tab=True).classes("source-link")
                    if description:
                        ui.label(url).classes("source-url")


def open_delete_dialog(service, lesson: dict, *, on_deleted=None) -> None:
    with ui.dialog() as dialog, ui.card().classes("dialog-card").style("max-width:520px"):
        with ui.column().classes("gap-2 w-full"):
            with ui.row().classes("items-center gap-2"):
                ui.icon("delete_forever").style("color:var(--bad);font-size:26px")
                ui.label("Удалить урок?").classes("dialog-title")
            ui.label(
                f"«{lesson['title']}» и вся его история будут удалены безвозвратно."
            ).classes("panel-sub")
            with ui.row().classes("w-full justify-end gap-2").style("margin-top:10px"):
                ui.button("Отмена", on_click=dialog.close).props("flat")
                delete_button = ui.button("Удалить").props("unelevated color=negative")

                async def confirm() -> None:
                    delete_button.props("loading")
                    try:
                        await ng_run.io_bound(service.delete_lesson, lesson["id"])
                    except Exception as exc:  # noqa: BLE001
                        ui.notify(str(exc), type="negative")
                        return
                    finally:
                        delete_button.props(remove="loading")
                    ui.notify(f"Урок #{lesson['id']} удалён", type="positive")
                    dialog.close()
                    await _changed(on_deleted)

                delete_button.on_click(confirm)
    dialog.open()


def open_import_dialog(service, *, on_done=None) -> None:
    state: dict = {"items": []}
    with ui.dialog() as dialog, ui.card().classes("dialog-card").style("max-width:620px"):
        with ui.row().classes("w-full items-start justify-between no-wrap"):
            with ui.column().classes("gap-0"):
                ui.label("Импорт").classes("eyebrow")
                ui.label("Загрузить уроки из JSON").classes("dialog-title")
                ui.label(
                    "Подходит файл экспорта этой панели или просто список уроков. "
                    "Точные дубли пропускаются."
                ).classes("panel-sub")
            ui.button(icon="close", on_click=dialog.close).props("flat round dense")

        summary = ui.label("Файл не выбран").classes("chip-soft")
        result_label = ui.label("").classes("panel-sub").style("white-space:pre-wrap")

        async def handle_upload(event) -> None:
            try:
                raw = event.content.read()
                payload = json.loads(raw.decode("utf-8-sig"))
            except Exception as exc:  # noqa: BLE001
                summary.set_text("Не удалось прочитать JSON")
                result_label.set_text(str(exc))
                ui.notify("Файл не разобран", type="negative")
                return
            items = payload.get("lessons") if isinstance(payload, dict) else payload
            if not isinstance(items, list):
                summary.set_text("В файле нет списка уроков")
                ui.notify("Ожидается список или объект с lessons", type="warning")
                return
            state["items"] = items
            summary.set_text(f"В файле уроков: {len(items)}")
            import_button.enable()

        upload = ui.upload(label="Файл JSON", auto_upload=True, on_upload=handle_upload)
        upload.props("accept=.json").classes("w-full")

        with ui.row().classes("w-full justify-end gap-2").style("margin-top:6px"):
            ui.button("Закрыть", on_click=dialog.close).props("flat")
            import_button = ui.button("Импортировать", icon="upload_file").props(
                "unelevated color=primary"
            )
            import_button.disable()

            async def do_import() -> None:
                import_button.props("loading")
                try:
                    result = await service.import_lessons(state["items"])
                except Exception as exc:  # noqa: BLE001
                    result_label.set_text(str(exc))
                    ui.notify("Импорт не выполнен", type="negative")
                    return
                finally:
                    import_button.props(remove="loading")
                lines = [
                    f"добавлено: {result['added']}",
                    f"дублей пропущено: {result['duplicates']}",
                    f"ошибок: {len(result['errors'])}",
                ]
                for error in result["errors"][:5]:
                    lines.append(f"  #{error['index']}: {error['error']}")
                result_label.set_text("\n".join(lines))
                summary.set_text("Импорт завершён")
                ui.notify(
                    f"Добавлено уроков: {result['added']}",
                    type="positive" if result["added"] else "info",
                )
                await _changed(on_done)

            import_button.on_click(do_import)
    dialog.open()


def export_memory(service) -> None:
    payload = service.export_lessons()
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    ui.download(data, f"memory-lessons-{date.today().isoformat()}.json")
    ui.notify(
        f"Выгружено уроков: {len(payload['lessons'])} · {human_bytes(len(data))}",
        type="positive",
    )
