"""Тестовое приложение панели: поиск намеренно медленный.

Страница обязана отдаться раньше, чем закончится поиск: иначе NiceGUI
упирается в ``response_timeout`` (3 с) и отвечает 500. Именно так падала
боевая ``/search?q=...``, когда переранжирование занимало больше трёх секунд.
"""
from __future__ import annotations

import asyncio

from nicegui import app, ui

from onesmcp_memory import ui_pages


class SlowSearchService:
    """Служба-заглушка: поиск висит, пока тест не отпустит его."""

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    def tags(self) -> dict:
        return {"tags": [], "total": 0}

    async def search(self, query, limit=5, tags=None) -> dict:
        self.started.set()
        await self.release.wait()
        return {
            "mode": "dense+sparse+colbert",
            "degraded": [],
            "results": [],
            "total_lessons": 0,
            "candidates": 0,
        }


app.state.memory = SlowSearchService()
ui.page("/search")(ui_pages.search_page)
ui.run()
