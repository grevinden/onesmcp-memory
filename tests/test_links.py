"""Связанные ссылки: хранение, валидация, история и миграция схемы.

Ссылка — это адрес (только http/https) и короткое описание, зачем идти.
Ссылки живут вместе с уроком, переезжают в историю правок и в выгрузку.
"""
from __future__ import annotations

import sqlite3

import pytest

from onesmcp_memory.models import LessonInput, Link, embedding_text
from onesmcp_memory.service import MemoryService
from onesmcp_memory.store import Store

LINKS = [
    {"url": "https://example.com/docs", "description": "Документация"},
    {"url": "http://example.com/faq", "description": "Частые вопросы"},
]


async def test_links_roundtrip(service: MemoryService):
    created = await service.add_lesson(
        title="Ссылки в уроке",
        lesson="Сохранять ссылки вместе с выводом",
        links=LINKS,
    )

    lesson = service.get_lesson(created["id"])

    assert lesson["links"] == LINKS


async def test_link_without_description_is_allowed(service: MemoryService):
    created = await service.add_lesson(
        title="Без описания", lesson="Вывод", links=[{"url": "https://example.com"}]
    )

    assert service.get_lesson(created["id"])["links"] == [
        {"url": "https://example.com", "description": ""}
    ]


async def test_empty_and_duplicate_links_are_cleaned(service: MemoryService):
    created = await service.add_lesson(
        title="Дубли",
        lesson="Вывод",
        links=[
            {"url": " ", "description": "пустая"},
            {"url": "https://example.com", "description": "первая"},
            {"url": "https://EXAMPLE.com", "description": "дубль"},
        ],
    )

    assert service.get_lesson(created["id"])["links"] == [
        {"url": "https://example.com", "description": "первая"}
    ]


@pytest.mark.parametrize(
    "url",
    ["ftp://example.com", "example.com", "javascript:alert(1)", "https://"],
)
async def test_only_http_links_are_accepted(service: MemoryService, url: str):
    with pytest.raises(ValueError, match="http"):
        await service.add_lesson(title="Плохая", lesson="Вывод", links=[{"url": url}])


async def test_too_many_links_are_rejected(service: MemoryService):
    links = [
        {"url": f"https://example.com/{index}"} for index in range(21)
    ]

    with pytest.raises(ValueError, match="больше 20"):
        await service.add_lesson(title="Много", lesson="Вывод", links=links)


async def test_long_description_is_rejected(service: MemoryService):
    with pytest.raises(ValueError, match="описание"):
        await service.add_lesson(
            title="Длинно",
            lesson="Вывод",
            links=[{"url": "https://example.com", "description": "x" * 501}],
        )


async def test_update_keeps_links_when_not_passed(service: MemoryService):
    created = await service.add_lesson(
        title="Урок", lesson="Вывод", links=LINKS
    )

    await service.update_lesson(created["id"], outcome="Результат")

    assert service.get_lesson(created["id"])["links"] == LINKS


async def test_update_replaces_and_clears_links(service: MemoryService):
    created = await service.add_lesson(
        title="Урок", lesson="Вывод", links=LINKS
    )

    await service.update_lesson(
        created["id"],
        links=[{"url": "https://example.org/new", "description": "Новое"}],
    )
    assert service.get_lesson(created["id"])["links"] == [
        {"url": "https://example.org/new", "description": "Новое"}
    ]

    await service.update_lesson(created["id"], links=[])
    assert service.get_lesson(created["id"])["links"] == []


async def test_links_are_archived_with_revision(service: MemoryService):
    created = await service.add_lesson(
        title="Урок", lesson="Вывод", links=LINKS
    )
    await service.update_lesson(created["id"], links=[])

    history = service.revisions(created["id"])["revisions"]

    assert history[0]["links"] == LINKS


async def test_export_import_keeps_links(service: MemoryService):
    await service.add_lesson(title="Урок", lesson="Вывод", links=LINKS)

    exported = service.export_lessons()
    assert exported["lessons"][0]["links"] == LINKS

    imported = await service.import_lessons(exported["lessons"])
    assert imported["duplicates"] == 1


async def test_search_result_contains_links(service: MemoryService):
    created = await service.add_lesson(
        title="Проведение документа", lesson="Проверить склад", links=LINKS
    )

    found = await service.search("склад")
    item = next(result for result in found["results"] if result["id"] == created["id"])

    assert item["links"] == LINKS


def test_embedding_text_contains_links():
    text = embedding_text(
        LessonInput(
            title="Урок",
            lesson="Вывод",
            links=(
                Link(
                    url="https://example.com/docs", description="Документация"
                ),
            ),
        )
    )

    assert "Ссылки" in text
    assert "Документация — https://example.com/docs" in text


def test_migration_adds_links_to_old_database(tmp_path):
    path = tmp_path / "old.db"
    con = sqlite3.connect(path)
    con.executescript(
        """
        CREATE TABLE lessons (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL, situation TEXT NOT NULL DEFAULT '',
            action TEXT NOT NULL DEFAULT '', outcome TEXT NOT NULL DEFAULT '',
            lesson TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, embed_hash TEXT NOT NULL,
            representations TEXT NOT NULL, dense BLOB NOT NULL,
            sparse TEXT NOT NULL, colbert BLOB,
            colbert_tokens INTEGER NOT NULL DEFAULT 0,
            colbert_dim INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE lesson_revisions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, lesson_id INTEGER NOT NULL,
            title TEXT NOT NULL, situation TEXT NOT NULL DEFAULT '',
            action TEXT NOT NULL DEFAULT '', outcome TEXT NOT NULL DEFAULT '',
            lesson TEXT NOT NULL, tags TEXT NOT NULL DEFAULT '[]',
            source TEXT NOT NULL DEFAULT '', created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, archived_at TEXT NOT NULL
        );
        INSERT INTO lessons (
            title, lesson, created_at, updated_at, embed_hash, representations,
            dense, sparse
        ) VALUES (
            'Старый', 'Вывод', '2026-01-01T00:00:00+00:00',
            '2026-01-01T00:00:00+00:00', 'hash', 'dense', x'00000000', '{}'
        );
        PRAGMA user_version = 2;
        """
    )
    con.commit()
    con.close()

    store = Store(path)
    try:
        lesson = store.get(1)
        assert lesson is not None
        assert lesson.links == ()
        assert store.revision_count() == 0
        columns = {
            row["name"]
            for row in store._con.execute("PRAGMA table_info(lessons)").fetchall()
        }
        assert "links" in columns
    finally:
        store.close()
