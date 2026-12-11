"""Ранжирование: косинус, разреженные веса, RRF и late interaction."""
from __future__ import annotations

import numpy as np

from onesmcp_memory.config import Settings
from onesmcp_memory.models import LessonInput
from onesmcp_memory.search import (
    Searcher,
    cosine_scores,
    maxsim,
    query_tokens,
    rrf_contribution,
    sparse_scores,
)
from onesmcp_memory.store import Store
from tests.conftest import vector_for


def test_cosine_scores_and_zero_query():
    dense = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

    scores = cosine_scores(dense, [1.0, 0.0])
    assert scores.tolist() == [1.0, 0.0]
    assert cosine_scores(dense, [0.0, 0.0]).tolist() == [0.0, 0.0]


def test_sparse_scores_intersection():
    sparse = [
        (np.asarray([1, 2]), np.asarray([0.5, 1.0], dtype=np.float32)),
        (np.asarray([3]), np.asarray([2.0], dtype=np.float32)),
    ]

    scores = sparse_scores(sparse, [1, 3], [1.0, 0.5])
    assert scores.tolist() == [0.5, 1.0]
    assert sparse_scores(sparse, [], []).tolist() == [0.0, 0.0]


def test_rrf_contribution_and_valid_mask():
    scores = np.asarray([0.1, 5.0, 0.2], dtype=np.float64)
    contribution, ranks = rrf_contribution(scores, k=60)

    assert ranks.tolist() == [3, 1, 2]
    assert contribution[1] > contribution[2] > contribution[0]

    masked, masked_ranks = rrf_contribution(
        scores, k=60, valid=np.asarray([True, False, True])
    )
    assert masked_ranks.tolist() == [2, 0, 1]
    assert masked[1] == 0.0
    assert masked[2] > masked[0]


def test_maxsim_counts_matching_tokens():
    query = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    document = np.asarray([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)

    assert maxsim(query, document) == 1.0


def test_searcher_prefers_similar_lesson(settings: Settings, store: Store):
    first = store.add(
        LessonInput(title="Ошибка проведения", lesson="Проверить склад"),
        vector_for("ошибка проведения документа проверить склад"),
        "hash-1",
    )
    store.add(
        LessonInput(title="Кофеварка", lesson="Перерыв перенесли"),
        vector_for("кофеварка перерыв офис"),
        "hash-2",
    )
    searcher = Searcher(store, settings)

    ranked = searcher.rank(vector_for("ошибка проведения документа"))
    assert ranked is not None
    candidates, total = ranked
    assert total == 2
    assert candidates[0].lesson_id == first
    assert candidates[0].rank_dense == 1
    assert candidates[0].rrf > candidates[1].rrf


def test_searcher_tag_filter(settings: Settings, store: Store):
    tagged = store.add(
        LessonInput(title="С тегом", lesson="Вывод", tags=("1С",)),
        vector_for("проведение документа"),
        "hash-1",
    )
    store.add(
        LessonInput(title="Без тега", lesson="Вывод"),
        vector_for("проведение документа"),
        "hash-2",
    )
    searcher = Searcher(store, settings)

    ranked = searcher.rank(vector_for("проведение"), tags=("1С",))
    assert ranked is not None
    candidates, total = ranked
    assert total == 1
    assert candidates[0].lesson_id == tagged
    assert searcher.rank(vector_for("проведение"), tags=("нет",)) is None


def test_searcher_colbert_stage(settings: Settings, store: Store):
    target = store.add(
        LessonInput(title="Проведение", lesson="Склад"),
        vector_for("ошибка проведения документа склад"),
        "hash-1",
    )
    store.add(
        LessonInput(title="Другое", lesson="Офис"),
        vector_for("офис перерыв кофеварка"),
        "hash-2",
    )
    searcher = Searcher(store, settings)
    ranked = searcher.rank(vector_for("ошибка проведения документа"))
    assert ranked is not None
    candidates, _total = ranked

    enriched, used = searcher.add_colbert(
        vector_for("ошибка проведения документа"), candidates
    )
    assert used is True
    assert enriched[0].lesson_id == target
    assert enriched[0].colbert is not None
    assert enriched[0].rank_colbert == 1


def test_searcher_colbert_absent_is_reported(settings: Settings, store: Store):
    store.add(
        LessonInput(title="Без мультивектора", lesson="Вывод"),
        vector_for("проведение документа", with_colbert=False),
        "hash-1",
    )
    searcher = Searcher(store, settings)
    ranked = searcher.rank(vector_for("проведение документа"))
    assert ranked is not None
    candidates, _total = ranked

    enriched, used = searcher.add_colbert(
        vector_for("проведение документа"), candidates
    )
    assert used is False
    assert enriched[0].colbert is None


def test_query_tokens_drop_stopwords_and_short_words():
    assert query_tokens("Как настроить 1cv8 для sqlpwd") == [
        "настроить",
        "1cv8",
        "sqlpwd",
    ]


def test_searcher_marks_exact_token_match(settings: Settings, store: Store):
    target = store.add(
        LessonInput(title="Автономный сервер", lesson="Пароль: sqlpwd.txt"),
        vector_for("сервер пароль"),
        "hash-1",
    )
    other = store.add(
        LessonInput(title="Другое", lesson="Совсем не о том"),
        vector_for("другое"),
        "hash-2",
    )
    searcher = Searcher(store, settings)

    ranked = searcher.rank(
        vector_for("редкий технический токен"), tokens=("sqlpwd",)
    )
    assert ranked is not None
    candidates, _total = ranked
    by_id = {candidate.lesson_id: candidate for candidate in candidates}

    assert by_id[target].exact is True
    assert by_id[target].lexical == 1.0
    assert by_id[target].rank_lexical == 1
    assert by_id[other].lexical == 0.0
    assert by_id[other].exact is False
