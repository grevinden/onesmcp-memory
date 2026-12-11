"""Хранилище: запись, чтение, векторы и неизменность даты создания."""
from __future__ import annotations

import numpy as np
import pytest

from onesmcp_memory.models import LessonInput
from onesmcp_memory.store import Store
from tests.conftest import vector_for

LESSON = LessonInput(
    title="Ошибка проведения документа",
    lesson="Проверять заполнение склада до проведения",
    situation="Документ не проводится",
    action="Открыл реквизиты",
    outcome="Склад был пуст",
    tags=("1С", "проведение"),
)


def test_add_and_get_roundtrip(store: Store):
    lesson_id = store.add(LESSON, vector_for("текст урока"), "hash-1")

    lesson = store.get(lesson_id)
    assert lesson is not None
    assert lesson.title == LESSON.title
    assert lesson.tags == ("1С", "проведение")
    assert lesson.created_at == lesson.updated_at


def test_find_by_hash(store: Store):
    lesson_id = store.add(LESSON, vector_for("текст урока"), "hash-1")

    found = store.find_by_hash("hash-1")
    assert found is not None
    assert found.id == lesson_id
    assert store.find_by_hash("нет-такого") is None


def test_update_keeps_created_at(store: Store):
    lesson_id = store.add(LESSON, vector_for("старый текст"), "hash-1")
    created = store.get(lesson_id).created_at

    changed = LessonInput(title="Новый заголовок", lesson="Новый вывод", tags=("1С",))
    assert store.update(lesson_id, changed, vector_for("новый текст"), "hash-2") is True

    lesson = store.get(lesson_id)
    assert lesson.title == "Новый заголовок"
    assert lesson.created_at == created
    assert lesson.updated_at >= created
    assert store.find_by_hash("hash-2") is not None
    assert store.find_by_hash("hash-1") is None


def test_update_missing_returns_false(store: Store):
    assert store.update(999, LESSON, vector_for("текст"), "hash") is False
    assert store.delete(999) is False


def test_lexical_hits_are_word_bounded_and_casefold(store: Store):
    first = store.add(
        LessonInput(title="Хранилище", lesson="Пароль в sqlpwd.txt"),
        vector_for("хранилище"),
        "hash-1",
    )
    second = store.add(
        LessonInput(title="Заметка", lesson="Pwd и internet"),
        vector_for("заметка"),
        "hash-2",
    )

    assert store.lexical_hits(["SQLPWD"]) == {first: 1}
    # Подстрока «pwd» внутри sqlpwd словом не считается, а отдельное Pwd — да.
    assert store.lexical_hits(["pwd"]) == {second: 1}
    # «net» внутри internet — не отдельное слово.
    assert store.lexical_hits(["net"]) == {}
    assert store.lexical_hits([]) == {}


def test_list_and_tag_filter(store: Store):
    first = store.add(LESSON, vector_for("первый"), "hash-1")
    second = store.add(
        LessonInput(title="Другое", lesson="Вывод", tags=("заметки",)),
        vector_for("второй"),
        "hash-2",
    )

    assert [lesson.id for lesson in store.list()] == [second, first]
    tagged = store.list(tags=["1С"])
    assert [lesson.id for lesson in tagged] == [first]
    # Регистр метки не важен.
    assert [lesson.id for lesson in store.list(tags=["1с"])] == [first]
    assert store.list(tags=["1С", "проведение"])[0].id == first
    assert store.list(tags=["1С", "заметки"]) == []


def test_load_index_and_colbert(store: Store):
    lesson_id = store.add(LESSON, vector_for("первый текст"), "hash-1")

    ids, dense, sparse, tags = store.load_index()
    assert ids.tolist() == [lesson_id]
    assert dense.shape == (1, 8)
    assert np.isclose(np.linalg.norm(dense[0]), 1.0)
    assert sparse[0][0].size > 0
    assert tags == [("1С", "проведение")]

    colbert = store.load_colbert([lesson_id])
    assert colbert[lesson_id] is not None
    assert colbert[lesson_id].shape[1] == 8
    assert store.load_colbert([]) == {}
    assert store.load_colbert([999]) == {}


def test_store_without_colbert(store: Store):
    lesson_id = store.add(LESSON, vector_for("текст", with_colbert=False), "hash-1")

    assert store.load_colbert([lesson_id])[lesson_id] is None
    counts = store.representation_counts()
    assert counts == {"lessons": 1, "dense": 1, "sparse": 1, "colbert": 0}


def test_vector_validation(store: Store):
    bad = vector_for("текст")
    bad = type(bad)(dense=[], sparse_indices=[], sparse_values=[], colbert=None)
    with pytest.raises(ValueError, match="dense"):
        store.add(LESSON, bad, "hash")


def test_schema_newer_is_refused(tmp_path):
    from onesmcp_memory.store import SCHEMA_VERSION

    store = Store(tmp_path / "memory.db")
    store._con.execute(f"PRAGMA user_version = {SCHEMA_VERSION + 1}")
    store._con.commit()
    store.close()

    with pytest.raises(RuntimeError, match="новее службы"):
        Store(tmp_path / "memory.db")


def test_text_for_matches_embedding_text(store: Store):
    lesson_id = store.add(LESSON, vector_for("текст"), "hash-1")
    lesson = store.get(lesson_id)

    text = store.text_for(lesson)
    assert text.startswith("Ошибка проведения документа")
    assert "Урок: Проверять заполнение склада до проведения" in text
    assert "Метки: 1С, проведение" in text


def test_text_for_includes_links(store: Store):
    from onesmcp_memory.models import Link

    lesson_id = store.add(
        LessonInput(
            title="Ссылки",
            lesson="Вывод",
            links=(Link("https://example.com", "Документация"),),
        ),
        vector_for("ссылки вывод"),
        "hash-links",
    )

    text = store.text_for(store.get(lesson_id))
    # Реранкер видит ровно тот текст, который уходил в эмбеддинг.
    assert "Ссылки: Документация — https://example.com" in text


def test_lexical_hits_ignore_link_json_keys(store: Store):
    from onesmcp_memory.models import Link

    lesson_id = store.add(
        LessonInput(
            title="Ссылка",
            lesson="Вывод",
            links=(Link("https://example.com", "Документация"),),
        ),
        vector_for("ссылка вывод"),
        "hash-links",
    )

    # Ключи JSON — не слова урока: «url» и «description» не находятся.
    assert store.lexical_hits(["url"]) == {}
    assert store.lexical_hits(["description"]) == {}
    assert store.lexical_hits(["документация"]) == {lesson_id: 1}
