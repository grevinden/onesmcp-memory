"""Страница поиска отдаётся, не дожидаясь поиска.

Боевая служба отвечала 500 на ``/search?q=...``, когда поиск с
переранжированием занимал больше ``response_timeout`` (3 с): панель ждала
поиск внутри построения страницы. Тест держит поиск занятым и требует, чтобы
страница открылась раньше, чем он закончится.
"""
from __future__ import annotations

import asyncio

import pytest
from nicegui import app
from nicegui.testing import User


@pytest.mark.nicegui_main_file("tests/ui_main.py")
async def test_search_page_opens_while_search_is_running(user: User) -> None:
    service = app.state.memory

    await asyncio.wait_for(user.open("/search?q=test"), timeout=2.5)
    await asyncio.wait_for(service.started.wait(), timeout=2.0)
    await user.should_see("Поиск")

    service.release.set()
    await asyncio.sleep(0.1)
