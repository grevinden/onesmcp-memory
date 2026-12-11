"""Поиск по урокам: dense, sparse, точные слова и ColBERT, затем переранжирование.

Три представления отвечают на разные вопросы. Dense ловит смысл и перефразы.
Sparse — точные термины и редкие имена. ColBERT сравнивает токены запроса с
токенами урока и потому не теряет детали, которые dense размывает. Четвёртый
сигнал — буквальное совпадение слов запроса: редкие технические токены вроде
``sqlpwd`` sparse может размыть на подсловах, а точное слово находит урок
сразу. Складывать оценки напрямую нельзя: шкалы разные. Поэтому порядок задаёт
RRF — сумма обратных рангов, — а верхушку перепроверяет реранкер.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .models import VectorSet
from .store import Store

_STOPWORDS = frozenset(
    {
        "как",
        "что",
        "для",
        "это",
        "или",
        "при",
        "без",
        "над",
        "под",
        "про",
        "все",
        "где",
        "когда",
        "если",
        "чтобы",
        "чем",
        "так",
        "его",
        "она",
        "они",
        "оно",
        "есть",
        "был",
        "была",
        "были",
        "будет",
        "нужно",
        "надо",
        "можно",
        "тоже",
        "ещё",
        "уже",
        "and",
        "the",
        "for",
        "with",
        "from",
        "this",
        "that",
        "are",
        "was",
        "were",
        "what",
        "how",
        "you",
        "your",
        "not",
        "can",
        "use",
        "when",
        "where",
    }
)


def query_tokens(text: str) -> list[str]:
    """Слова запроса для точного совпадения: без стоп-слов и коротких обрывков."""
    tokens: list[str] = []
    seen: set[str] = set()
    for word in re.findall(r"\w+", text.casefold(), flags=re.UNICODE):
        if len(word) < 3 or word in _STOPWORDS or word in seen:
            continue
        seen.add(word)
        tokens.append(word)
    return tokens


def cosine_scores(dense: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Косинус для всех строк: dense уже нормирован при сборке индекса."""
    query = np.asarray(query, dtype=np.float32)
    norm = float(np.linalg.norm(query))
    if norm == 0.0:
        return np.zeros(dense.shape[0], dtype=np.float32)
    return dense @ (query / norm)


def sparse_scores(
    sparse: list[tuple[np.ndarray, np.ndarray]],
    query_indices: list[int],
    query_values: list[float],
) -> np.ndarray:
    """Скалярное произведение разреженных весов запроса и уроков."""
    weights = {
        int(index): float(value)
        for index, value in zip(query_indices, query_values, strict=True)
    }
    scores = np.zeros(len(sparse), dtype=np.float32)
    if not weights:
        return scores
    for position, (indices, values) in enumerate(sparse):
        total = 0.0
        for index, value in zip(indices.tolist(), values.tolist(), strict=True):
            query_value = weights.get(index)
            if query_value is not None:
                total += query_value * value
        scores[position] = total
    return scores


def rrf_contribution(
    scores: np.ndarray, k: int, valid: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Вклад ``1/(k+rank)`` и ранги; ``valid`` исключает пустые представления."""
    count = scores.shape[0]
    if valid is None:
        valid = np.ones(count, dtype=bool)
    contribution = np.zeros(count, dtype=np.float64)
    ranks = np.zeros(count, dtype=np.int32)
    positions = np.flatnonzero(valid)
    if positions.size == 0:
        return contribution, ranks
    order = positions[np.argsort(-scores[positions], kind="stable")]
    for rank, position in enumerate(order.tolist(), start=1):
        contribution[position] = 1.0 / (k + rank)
        ranks[position] = rank
    return contribution, ranks


def maxsim(query: np.ndarray, document: np.ndarray) -> float:
    """Late interaction: сумма по токенам запроса максимумов по документу."""
    similarity = query @ document.T
    return float(similarity.max(axis=1).sum())


def dense_score(document: list[float], query: list[float]) -> float:
    """Косинус одного документа: для версий, которых нет в общем индексе."""
    vector = np.asarray(document, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if norm == 0.0:
        return 0.0
    matrix = (vector / norm).reshape(1, -1)
    return float(cosine_scores(matrix, np.asarray(query, dtype=np.float32))[0])


def sparse_score(
    document_indices: list[int],
    document_values: list[float],
    query_indices: list[int],
    query_values: list[float],
) -> float:
    """Скалярное произведение sparse одного документа с запросом."""
    document = (
        np.asarray(document_indices, dtype=np.int64),
        np.asarray(document_values, dtype=np.float32),
    )
    return float(sparse_scores([document], query_indices, query_values)[0])


def colbert_score(
    query: list[list[float]] | None, document: list[list[float]] | None
) -> float | None:
    """Late interaction для одной пары; ``None``, если мультивектора нет."""
    if not query or not document:
        return None
    return maxsim(
        np.asarray(query, dtype=np.float32),
        np.asarray(document, dtype=np.float32),
    )


@dataclass(frozen=True)
class Candidate:
    lesson_id: int
    dense: float
    sparse: float
    colbert: float | None
    rank_dense: int
    rank_sparse: int
    rank_colbert: int | None
    rrf: float
    rerank: float | None = None
    lexical: float = 0.0
    rank_lexical: int | None = None
    exact: bool = False


class Searcher:
    """Поиск с кэшем dense/sparse: они перечитываются только после записи."""

    def __init__(self, store: Store, settings: Settings) -> None:
        self.store = store
        self.settings = settings
        self._version = -1
        self._ids = np.empty(0, dtype=np.int64)
        self._dense = np.empty((0, 0), dtype=np.float32)
        self._sparse: list[tuple[np.ndarray, np.ndarray]] = []
        self._tags: list[tuple[str, ...]] = []

    def _ensure_index(self) -> None:
        if self._version == self.store.version:
            return
        ids, dense, sparse, tags = self.store.load_index()
        if dense.size:
            norms = np.linalg.norm(dense, axis=1, keepdims=True)
            norms[norms == 0.0] = 1.0
            dense = dense / norms
        self._ids, self._dense, self._sparse, self._tags = ids, dense, sparse, tags
        self._version = self.store.version

    def _positions_for_tags(self, tags: tuple[str, ...]) -> np.ndarray:
        if not tags:
            return np.arange(self._ids.shape[0])
        wanted = {tag.casefold() for tag in tags}
        mask = np.asarray(
            [wanted.issubset({tag.casefold() for tag in row}) for row in self._tags],
            dtype=bool,
        )
        return np.flatnonzero(mask)

    def rank(
        self,
        query: VectorSet,
        tags: tuple[str, ...] = (),
        tokens: tuple[str, ...] = (),
    ) -> tuple[list[Candidate], int] | None:
        """Отбор dense+sparse+точные слова: кандидаты, их оценки и ранги."""
        self._ensure_index()
        positions = self._positions_for_tags(tags)
        if positions.size == 0:
            return None
        sub_ids = self._ids[positions]
        sub_dense = self._dense[positions]
        sub_sparse = [self._sparse[position] for position in positions.tolist()]

        dense = cosine_scores(sub_dense, np.asarray(query.dense, dtype=np.float32))
        sparse = sparse_scores(sub_sparse, query.sparse_indices, query.sparse_values)
        lexical = np.zeros(sub_ids.shape[0], dtype=np.float32)
        if tokens:
            hits = self.store.lexical_hits(tokens)
            if hits:
                total = float(len(tokens))
                for position, lesson_id in enumerate(sub_ids.tolist()):
                    count = hits.get(lesson_id, 0)
                    if count:
                        lexical[position] = count / total
        dense_part, dense_ranks = rrf_contribution(dense, self.settings.rrf_k)
        sparse_part, sparse_ranks = rrf_contribution(sparse, self.settings.rrf_k)
        lexical_part, lexical_ranks = rrf_contribution(
            lexical, self.settings.rrf_k, valid=lexical > 0
        )
        combined = dense_part + sparse_part + lexical_part

        keep = min(self.settings.candidate_limit, sub_ids.shape[0])
        order = np.argsort(-combined, kind="stable")[:keep]
        candidates = [
            Candidate(
                lesson_id=int(sub_ids[index]),
                dense=float(dense[index]),
                sparse=float(sparse[index]),
                colbert=None,
                rank_dense=int(dense_ranks[index]),
                rank_sparse=int(sparse_ranks[index]),
                rank_colbert=None,
                rrf=float(combined[index]),
                lexical=float(lexical[index]),
                rank_lexical=(
                    int(lexical_ranks[index]) if lexical[index] > 0 else None
                ),
                exact=bool(tokens) and float(lexical[index]) >= 1.0,
            )
            for index in order.tolist()
        ]
        return candidates, int(positions.size)

    def add_colbert(
        self, query: VectorSet, candidates: list[Candidate]
    ) -> tuple[list[Candidate], bool]:
        """Добавить late interaction к уже отобранным кандидатам."""
        if not query.colbert or not candidates:
            return candidates, False
        ids = [candidate.lesson_id for candidate in candidates]
        documents = self.store.load_colbert(ids)
        query_tokens = np.asarray(query.colbert, dtype=np.float32)
        scores = np.full(len(candidates), -np.inf, dtype=np.float64)
        valid = np.zeros(len(candidates), dtype=bool)
        for position, lesson_id in enumerate(ids):
            document = documents.get(lesson_id)
            if document is None or document.size == 0:
                continue
            scores[position] = maxsim(query_tokens, document)
            valid[position] = True
        if not valid.any():
            return candidates, False
        part, ranks = rrf_contribution(scores, self.settings.rrf_k, valid=valid)
        enriched = [
            Candidate(
                lesson_id=candidate.lesson_id,
                dense=candidate.dense,
                sparse=candidate.sparse,
                colbert=float(scores[position]) if valid[position] else None,
                rank_dense=candidate.rank_dense,
                rank_sparse=candidate.rank_sparse,
                rank_colbert=int(ranks[position]) if valid[position] else None,
                rrf=candidate.rrf + float(part[position]),
                lexical=candidate.lexical,
                rank_lexical=candidate.rank_lexical,
                exact=candidate.exact,
            )
            for position, candidate in enumerate(candidates)
        ]
        enriched.sort(key=lambda item: -item.rrf)
        return enriched, True
