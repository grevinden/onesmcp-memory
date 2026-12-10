"""Смысловые операции памяти: добавить урок, найти, обновить, удалить.

Служба не хранит «просто текст»: у урока есть поля, а у полей — пределы.
Проверки здесь, а не в MCP-обёртке, чтобы одинаково работать и из тестов,
и из инструментов.
"""
from __future__ import annotations

import hashlib

import anyio

from .config import Settings
from .models import Lesson, LessonInput, VectorSet, embedding_text
from .search import Candidate, Searcher
from .store import Store
from .vectors import EmbeddingsClient, EmbeddingsError

MAX_TITLE = 300
MAX_FIELD = 4000
MAX_SOURCE = 500
MAX_TAGS = 20
MAX_TAG = 50
MAX_QUERY = 2000
MAX_LIMIT = 50


def _text(value: str, *, name: str, limit: int, required: bool = False) -> str:
    result = (value or "").strip()
    if required and not result:
        raise ValueError(f"{name}: поле обязательно")
    if len(result) > limit:
        raise ValueError(f"{name}: больше {limit} символов")
    return result


def _tags(tags: list[str] | None) -> tuple[str, ...]:
    cleaned: list[str] = []
    for tag in tags or []:
        value = (tag or "").strip()
        if not value:
            continue
        if len(value) > MAX_TAG:
            raise ValueError(f"метка длиннее {MAX_TAG} символов: {value!r}")
        if value.casefold() not in {item.casefold() for item in cleaned}:
            cleaned.append(value)
    if len(cleaned) > MAX_TAGS:
        raise ValueError(f"меток больше {MAX_TAGS}")
    return tuple(cleaned)


def _lesson_input(
    *,
    title: str,
    lesson: str,
    situation: str = "",
    action: str = "",
    outcome: str = "",
    tags: list[str] | None = None,
    source: str = "",
) -> LessonInput:
    return LessonInput(
        title=_text(title, name="title", limit=MAX_TITLE, required=True),
        lesson=_text(lesson, name="lesson", limit=MAX_FIELD, required=True),
        situation=_text(situation, name="situation", limit=MAX_FIELD),
        action=_text(action, name="action", limit=MAX_FIELD),
        outcome=_text(outcome, name="outcome", limit=MAX_FIELD),
        tags=_tags(tags),
        source=_text(source, name="source", limit=MAX_SOURCE),
    )


def _embed_hash(lesson: LessonInput) -> str:
    return hashlib.sha256(embedding_text(lesson).encode("utf-8")).hexdigest()


class MemoryService:
    def __init__(
        self,
        settings: Settings,
        *,
        store: Store | None = None,
        client: EmbeddingsClient | None = None,
    ) -> None:
        settings.validate()
        self.settings = settings
        self.store = store or Store(settings.db_path)
        self.client = client or EmbeddingsClient(
            settings.embeddings_url,
            embeddings_timeout=settings.embeddings_timeout,
            rerank_timeout=settings.rerank_timeout,
            capabilities_ttl=settings.capabilities_ttl,
        )
        self.searcher = Searcher(self.store, settings)

    async def close(self) -> None:
        await self.client.close()
        self.store.close()

    # ---------- запись ----------

    async def add_lesson(
        self,
        *,
        title: str,
        lesson: str,
        situation: str = "",
        action: str = "",
        outcome: str = "",
        tags: list[str] | None = None,
        source: str = "",
    ) -> dict:
        item = _lesson_input(
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            source=source,
        )
        digest = _embed_hash(item)
        existing = self.store.find_by_hash(digest)
        if existing is not None:
            return {
                "id": existing.id,
                "duplicate": True,
                "message": "такой урок уже сохранён — ничего не добавлено",
                "representations": [],
            }
        vector, mode = await self._encode([embedding_text(item)])
        lesson_id = self.store.add(item, vector, digest)
        return {
            "id": lesson_id,
            "duplicate": False,
            "representations": list(vector.representations),
            "mode": mode,
            "colbert_tokens": len(vector.colbert or []),
        }

    async def update_lesson(
        self,
        lesson_id: int,
        *,
        title: str | None = None,
        lesson: str | None = None,
        situation: str | None = None,
        action: str | None = None,
        outcome: str | None = None,
        tags: list[str] | None = None,
        source: str | None = None,
    ) -> dict:
        current = self.store.get(lesson_id)
        if current is None:
            raise ValueError(f"урок {lesson_id} не найден")
        merged = _lesson_input(
            title=current.title if title is None else title,
            lesson=current.lesson if lesson is None else lesson,
            situation=current.situation if situation is None else situation,
            action=current.action if action is None else action,
            outcome=current.outcome if outcome is None else outcome,
            tags=list(current.tags) if tags is None else tags,
            source=current.source if source is None else source,
        )
        digest = _embed_hash(merged)
        vector, mode = await self._encode([embedding_text(merged)])
        if not self.store.update(lesson_id, merged, vector, digest):
            raise ValueError(f"урок {lesson_id} исчез во время обновления")
        return {
            "id": lesson_id,
            "updated": True,
            "representations": list(vector.representations),
            "mode": mode,
            "colbert_tokens": len(vector.colbert or []),
        }

    def delete_lesson(self, lesson_id: int) -> dict:
        if not self.store.delete(lesson_id):
            raise ValueError(f"урок {lesson_id} не найден")
        return {"id": lesson_id, "deleted": True}

    # ---------- чтение ----------

    def get_lesson(self, lesson_id: int) -> dict:
        lesson = self.store.get(lesson_id)
        if lesson is None:
            raise ValueError(f"урок {lesson_id} не найден")
        return lesson.as_dict()

    def list_lessons(
        self, *, limit: int = 20, offset: int = 0, tags: list[str] | None = None
    ) -> dict:
        limit = _limit(limit, default=20)
        if offset < 0:
            raise ValueError("offset: не может быть отрицательным")
        normalization = _tags(tags)
        lessons = self.store.list(limit=limit, offset=offset, tags=normalization)
        return {
            "lessons": [lesson.as_dict() for lesson in lessons],
            "total": self.store.count(normalization),
            "all_lessons": self.store.count(),
            "limit": limit,
            "offset": offset,
        }

    async def search(
        self, query: str, *, limit: int = 5, tags: list[str] | None = None
    ) -> dict:
        query = _text(query, name="query", limit=MAX_QUERY, required=True)
        limit = _limit(limit, default=5)
        normalization = _tags(tags)
        vector, mode = await self._encode([query])
        payload: dict[str, object] = {
            "query": query,
            "mode": mode,
            "degraded": [],
            "results": [],
        }
        degraded: list[str] = payload["degraded"]
        if not vector.sparse_indices:
            degraded.append(
                "sparse: служба расчёта не отдала лексические веса, поиск только по смыслу"
            )
        if not vector.colbert:
            degraded.append(
                "colbert: служба расчёта не отдала мультивектор (старое звено) — "
                "поиск без late interaction"
            )

        ranked = await anyio.to_thread.run_sync(
            lambda: self.searcher.rank(vector, normalization)
        )
        if ranked is None:
            payload["total_lessons"] = self.store.count()
            payload["candidates"] = 0
            return payload
        candidates, total = ranked
        payload["total_lessons"] = self.store.count()
        payload["candidates"] = total

        if vector.colbert:
            head = candidates[: self.settings.colbert_limit]
            tail = candidates[len(head) :]
            head, colbert_used = await anyio.to_thread.run_sync(
                lambda: self.searcher.add_colbert(vector, head)
            )
            if colbert_used:
                candidates = head + tail
                candidates.sort(key=lambda item: -item.rrf)
            else:
                degraded.append(
                    "colbert: у отобранных уроков нет мультивектора — "
                    "этап late interaction пропущен"
                )
        payload["mode"] = mode

        shortlist = candidates[: min(self.settings.rerank_limit, len(candidates))]
        lessons = {candidate.lesson_id: self.store.get(candidate.lesson_id) for candidate in shortlist}
        pairs = [
            (str(candidate.lesson_id), self.store.text_for(lessons[candidate.lesson_id]))
            for candidate in shortlist
            if lessons.get(candidate.lesson_id) is not None
        ]
        scores: list[float] | None = None
        if pairs:
            scores, reason = await self.client.rerank(query, pairs)
            if scores is None:
                degraded.append(f"rerank: {reason}")
            elif scores:
                mode += "+rerank"
                payload["mode"] = mode
                by_id = {
                    int(lesson_id): score
                    for (lesson_id, _body), score in zip(pairs, scores)
                }
                shortlist = [
                    Candidate(
                        lesson_id=candidate.lesson_id,
                        dense=candidate.dense,
                        sparse=candidate.sparse,
                        colbert=candidate.colbert,
                        rank_dense=candidate.rank_dense,
                        rank_sparse=candidate.rank_sparse,
                        rank_colbert=candidate.rank_colbert,
                        rrf=candidate.rrf,
                        rerank=by_id.get(candidate.lesson_id),
                    )
                    for candidate in shortlist
                ]
                shortlist.sort(
                    key=lambda item: (
                        item.rerank if item.rerank is not None else float("-inf"),
                        item.rrf,
                    ),
                    reverse=True,
                )
        payload["results"] = [
            self._result(candidate, lessons.get(candidate.lesson_id))
            for candidate in shortlist[:limit]
        ]
        return payload

    def stats(self) -> dict:
        counts = self.store.representation_counts()
        return {
            "lessons": counts["lessons"],
            "db_path": str(self.store.path),
            "db_bytes": self.store.db_bytes(),
            "representations": counts,
            "embeddings_url": self.settings.embeddings_url,
            "colbert_max_tokens": self.settings.colbert_max_tokens,
            "candidate_limit": self.settings.candidate_limit,
            "rerank_limit": self.settings.rerank_limit,
        }

    # ---------- служебное ----------

    async def _encode(self, texts: list[str]) -> tuple[VectorSet, str]:
        try:
            vectors, mode = await self.client.encode(
                texts, max_length=self.settings.colbert_max_tokens
            )
        except EmbeddingsError as error:
            raise ValueError(
                f"не удалось посчитать векторы: {error}. "
                "Проверьте, что служба расчёта запущена и отвечает на /stats."
            ) from error
        return vectors[0], mode

    @staticmethod
    def _result(candidate: Candidate, lesson: Lesson | None) -> dict:
        payload = lesson.as_dict() if lesson else {"id": candidate.lesson_id}
        payload["scores"] = {
            "dense": round(candidate.dense, 6),
            "sparse": round(candidate.sparse, 6),
            "colbert": None if candidate.colbert is None else round(candidate.colbert, 6),
            "rrf": round(candidate.rrf, 8),
            "rerank": None if candidate.rerank is None else round(candidate.rerank, 6),
        }
        payload["ranks"] = {
            "dense": candidate.rank_dense,
            "sparse": candidate.rank_sparse,
            "colbert": candidate.rank_colbert,
        }
        return payload


def _limit(value: int, *, default: int) -> int:
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("limit: ожидается целое число")
    if not 1 <= value <= MAX_LIMIT:
        raise ValueError(f"limit: допустимо 1…{MAX_LIMIT}")
    return value
