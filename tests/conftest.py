"""Общие заготовки тестов: фейковый вычислитель и временная служба.

Фейк считает представления детерминированно и без модели: dense — мешок слов,
sparse — те же слова как веса, ColBERT — one-hot на слово. Этого достаточно,
чтобы проверить ранжирование, RRF и деградацию, не поднимая GPU.
"""
from __future__ import annotations

import re
import zlib
from pathlib import Path

import numpy as np
import pytest

from onesmcp_memory.config import Settings
from onesmcp_memory.models import VectorSet
from onesmcp_memory.service import MemoryService
from onesmcp_memory.store import Store

DIM = 8
SPARSE_MOD = 1000


def words(text: str) -> list[str]:
    return [word.casefold() for word in re.findall(r"\w+", text, flags=re.UNICODE)]


def token_id(word: str) -> int:
    return zlib.crc32(word.encode("utf-8"))


def vector_for(text: str, *, with_colbert: bool = True) -> VectorSet:
    tokens = words(text)
    dense = np.zeros(DIM, dtype=np.float32)
    for word in tokens:
        dense[token_id(word) % DIM] += 1.0
    norm = float(np.linalg.norm(dense))
    if norm:
        dense /= norm
    unique = sorted({token_id(word) % SPARSE_MOD for word in tokens})
    colbert = None
    if with_colbert:
        colbert = []
        for word in tokens:
            token = np.zeros(DIM, dtype=np.float32)
            token[token_id(word) % DIM] = 1.0
            colbert.append(token.tolist())
    return VectorSet(
        dense=dense.tolist(),
        sparse_indices=unique,
        sparse_values=[1.0 for _ in unique],
        colbert=colbert,
    )


class FakeClient:
    """Подмена HTTP-клиента: те же методы, без сети."""

    def __init__(self, *, colbert: bool = True, rerank: bool = True) -> None:
        self.colbert = colbert
        self.rerank_available = rerank
        self.encode_calls: list[list[str]] = []
        self.rerank_calls: list[tuple[str, list[tuple[str, str]]]] = []

    async def encode(self, texts, *, max_length=None):
        self.encode_calls.append(list(texts))
        vectors = [vector_for(text, with_colbert=self.colbert) for text in texts]
        mode = "dense+sparse+colbert" if self.colbert else "dense+sparse"
        return vectors, mode

    async def rerank(self, query, candidates):
        self.rerank_calls.append((query, list(candidates)))
        if not self.rerank_available:
            return None, "переранжирование недоступно на службе расчёта"
        query_words = set(words(query))
        scores = [
            float(len(query_words & set(words(text))))
            for _identifier, text in candidates
        ]
        return scores, None

    async def stats(self):
        return {
            "version": "test",
            "device": "cpu",
            "model_name": "fake",
            "capabilities": ["dense", "sparse", "colbert"],
            "reranker_loaded": self.rerank_available,
            "reranker_failed": False,
        }

    async def close(self) -> None:
        return None


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        db_path=tmp_path / "memory.db",
        colbert_max_tokens=64,
        candidate_limit=50,
        colbert_limit=10,
        rerank_limit=10,
        rrf_k=60,
    )


@pytest.fixture
def store(settings: Settings) -> Store:
    store = Store(settings.db_path)
    yield store
    store.close()


@pytest.fixture
def fake_client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def service(settings: Settings, fake_client: FakeClient) -> MemoryService:
    service = MemoryService(settings, client=fake_client)
    yield service
    service.store.close()
