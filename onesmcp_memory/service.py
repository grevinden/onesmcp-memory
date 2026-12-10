"""Смысловые операции памяти: добавить урок, найти, обновить, удалить.

Служба не хранит «просто текст»: у урока есть поля, а у полей — пределы.
Проверки здесь, а не в MCP-обёртке, чтобы одинаково работать и из тестов,
и из инструментов.
"""
from __future__ import annotations

import hashlib
import time
from urllib.parse import urlsplit

import anyio

from . import __version__
from .config import Settings
from .models import Lesson, LessonInput, Link, VectorSet, embedding_text
from .search import Candidate, Searcher
from .store import Store, utc_now
from .vectors import EmbeddingsClient, EmbeddingsError

MAX_TITLE = 300
MAX_FIELD = 4000
MAX_TAGS = 20
MAX_TAG = 50
MAX_LINKS = 20
MAX_URL = 2000
MAX_LINK_DESCRIPTION = 500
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


def _links(links: list[dict] | list[Link] | None) -> tuple[Link, ...]:
    """Связанные интернет-ресурсы: только http(s), с коротким описанием.

    Пустой адрес в списке пропускается: форма интерфейса присылает пустые
    строки, и это не ошибка. Дубли по адресу схлопываются.
    """
    cleaned: list[Link] = []
    seen: set[str] = set()
    for item in links or []:
        if isinstance(item, Link):
            url, description = item.url, item.description
        elif isinstance(item, dict):
            url, description = item.get("url", ""), item.get("description", "")
        else:
            raise TypeError("links: каждая ссылка — объект {url, description}")
        url = (url or "").strip()
        description = (description or "").strip()
        if not url:
            continue
        if len(url) > MAX_URL:
            raise ValueError(f"ссылка длиннее {MAX_URL} символов: {url!r}")
        parsed = urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(
                f"ссылка должна начинаться с http:// или https://: {url!r}"
            )
        if len(description) > MAX_LINK_DESCRIPTION:
            raise ValueError(
                f"описание ссылки длиннее {MAX_LINK_DESCRIPTION} символов: {url!r}"
            )
        key = url.casefold()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(Link(url=url, description=description))
    if len(cleaned) > MAX_LINKS:
        raise ValueError(f"ссылок больше {MAX_LINKS}")
    return tuple(cleaned)


def _lesson_input(
    *,
    title: str,
    lesson: str,
    situation: str = "",
    action: str = "",
    outcome: str = "",
    tags: list[str] | None = None,
    links: list[dict] | list[Link] | None = None,
) -> LessonInput:
    return LessonInput(
        title=_text(title, name="title", limit=MAX_TITLE, required=True),
        lesson=_text(lesson, name="lesson", limit=MAX_FIELD, required=True),
        situation=_text(situation, name="situation", limit=MAX_FIELD),
        action=_text(action, name="action", limit=MAX_FIELD),
        outcome=_text(outcome, name="outcome", limit=MAX_FIELD),
        tags=_tags(tags),
        links=_links(links),
    )


def _embed_hash(lesson: LessonInput) -> str:
    return hashlib.sha256(embedding_text(lesson).encode("utf-8")).hexdigest()


def _as_input(lesson: Lesson) -> LessonInput:
    """Сохранённый урок как вход: для сравнения «изменилось ли что-нибудь»."""
    return LessonInput(
        title=lesson.title,
        lesson=lesson.lesson,
        situation=lesson.situation,
        action=lesson.action,
        outcome=lesson.outcome,
        tags=lesson.tags,
        links=lesson.links,
    )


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
        links: list[dict] | list[Link] | None = None,
    ) -> dict:
        item = _lesson_input(
            title=title,
            lesson=lesson,
            situation=situation,
            action=action,
            outcome=outcome,
            tags=tags,
            links=links,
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
        links: list[dict] | list[Link] | None = None,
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
            links=list(current.links) if links is None else links,
        )
        if merged == _as_input(current):
            # Ничего не изменилось: не тратим расчёт и не плодим версию.
            return {
                "id": lesson_id,
                "updated": False,
                "unchanged": True,
                "updated_at": current.updated_at,
                "revisions": len(self.store.revisions(lesson_id)),
            }
        digest = _embed_hash(merged)
        vector, mode = await self._encode([embedding_text(merged)])
        if not self.store.update(lesson_id, merged, vector, digest):
            raise ValueError(f"урок {lesson_id} исчез во время обновления")
        fresh = self.store.get(lesson_id)
        return {
            "id": lesson_id,
            "updated": True,
            "representations": list(vector.representations),
            "mode": mode,
            "colbert_tokens": len(vector.colbert or []),
            "created_at": current.created_at,
            "updated_at": fresh.updated_at if fresh else current.updated_at,
            "revisions": len(self.store.revisions(lesson_id)),
        }

    def delete_lesson(self, lesson_id: int) -> dict:
        if not self.store.delete(lesson_id):
            raise ValueError(f"урок {lesson_id} не найден")
        return {"id": lesson_id, "deleted": True}

    # ---------- метки ----------

    def tags(self) -> dict:
        tags = self.store.tag_counts()
        return {"tags": tags, "total": len(tags)}

    async def rename_tag(self, tag: str, new_tag: str) -> dict:
        """Переименовать метку во всех уроках и пересчитать их представления.

        Метка входит в текст, который уходит в модель, поэтому одной правкой
        JSON не обойтись: векторы и хеш дубля должны соответствовать новому
        тексту. История правок сохраняется у каждого затронутого урока.
        """
        old = _tags([tag])
        new = _tags([new_tag])
        if not old or not new:
            raise ValueError("метка не может быть пустой")
        source, target = old[0], new[0]
        lessons = [
            lesson
            for lesson in self.store.all_lessons()
            if any(item.casefold() == source.casefold() for item in lesson.tags)
        ]
        if not lessons:
            raise ValueError(f"метка {source!r} не найдена")
        return await self._rewrite_tags(
            lessons,
            lambda tags: [
                target if item.casefold() == source.casefold() else item
                for item in tags
            ],
            action="renamed",
        )

    async def delete_tag(self, tag: str) -> dict:
        """Убрать метку из всех уроков и пересчитать их представления."""
        cleaned = _tags([tag])
        if not cleaned:
            raise ValueError("метка не может быть пустой")
        source = cleaned[0]
        lessons = [
            lesson
            for lesson in self.store.all_lessons()
            if any(item.casefold() == source.casefold() for item in lesson.tags)
        ]
        if not lessons:
            raise ValueError(f"метка {source!r} не найдена")
        return await self._rewrite_tags(
            lessons,
            lambda tags: [
                item for item in tags if item.casefold() != source.casefold()
            ],
            action="deleted",
        )

    async def _rewrite_tags(self, lessons: list[Lesson], mapper, *, action: str) -> dict:
        inputs: list[LessonInput] = []
        for lesson in lessons:
            tags = mapper(list(lesson.tags))
            inputs.append(
                _lesson_input(
                    title=lesson.title,
                    lesson=lesson.lesson,
                    situation=lesson.situation,
                    action=lesson.action,
                    outcome=lesson.outcome,
                    tags=tags,
                    links=lesson.links,
                )
            )
        vectors, mode = await self._encode_texts([embedding_text(item) for item in inputs])
        for lesson, item, vector in zip(lessons, inputs, vectors):
            if not self.store.update(lesson.id, item, vector, _embed_hash(item)):
                raise ValueError(f"урок {lesson.id} исчез во время правки метки")
        return {
            "tag": action,
            "affected": len(inputs),
            "mode": mode,
            "ids": [lesson.id for lesson in lessons],
        }

    # ---------- версии ----------

    def revisions(self, lesson_id: int) -> dict:
        if self.store.get(lesson_id) is None:
            raise ValueError(f"урок {lesson_id} не найден")
        revisions = self.store.revisions(lesson_id)
        return {
            "lesson_id": lesson_id,
            "revisions": revisions,
            "total": len(revisions),
        }

    # ---------- обмен ----------

    def export_lessons(self) -> dict:
        return {
            "format": "onesmcp-memory/lessons",
            "version": __version__,
            "exported_at": utc_now(),
            "lessons": [lesson.as_dict() for lesson in self.store.all_lessons()],
        }

    async def import_lessons(self, items: list[dict]) -> dict:
        """Добавить уроки из выгрузки: дубли пропускаются, ошибки собираются."""
        if not isinstance(items, list):
            raise TypeError("ожидается список уроков")
        added: list[int] = []
        duplicates: list[int] = []
        errors: list[dict] = []
        for index, item in enumerate(items, start=1):
            if not isinstance(item, dict):
                errors.append({"index": index, "error": "элемент не объект"})
                continue
            try:
                result = await self.add_lesson(
                    title=item.get("title", ""),
                    lesson=item.get("lesson", ""),
                    situation=item.get("situation", ""),
                    action=item.get("action", ""),
                    outcome=item.get("outcome", ""),
                    tags=item.get("tags"),
                    links=item.get("links"),
                )
            except (ValueError, TypeError, AttributeError) as error:
                errors.append({"index": index, "error": str(error)})
                continue
            if result.get("duplicate"):
                duplicates.append(result["id"])
            else:
                added.append(result["id"])
        return {
            "added": len(added),
            "duplicates": len(duplicates),
            "errors": errors,
            "added_ids": added,
            "duplicate_ids": duplicates,
        }

    # ---------- состояние ----------

    async def embeddings_status(self) -> dict:
        """Живая проверка звена расчёта: доступность, задержка, возможности."""
        started = time.perf_counter()
        stats = await self.client.stats()
        latency_ms = round((time.perf_counter() - started) * 1000)
        payload: dict[str, object] = {
            "url": self.settings.embeddings_url,
            "latency_ms": latency_ms,
            "reachable": stats is not None,
        }
        if stats is None:
            payload["error"] = (
                "служба расчёта не ответила на /stats за 5 с: "
                "проверьте адрес и сеть"
            )
            return payload
        payload.update(
            {
                "version": stats.get("version"),
                "device": stats.get("device"),
                "model": stats.get("model"),
                "capabilities": stats.get("capabilities") or [],
                "rerank": stats.get("rerank"),
            }
        )
        return payload

    # ---------- чтение ----------

    def get_lesson(self, lesson_id: int, *, include_history: bool = False) -> dict:
        lesson = self.store.get(lesson_id)
        if lesson is None:
            raise ValueError(f"урок {lesson_id} не найден")
        payload = lesson.as_dict()
        if include_history:
            payload["revisions"] = self.store.revisions(lesson_id)
        return payload

    def list_lessons(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        tags: list[str] | None = None,
        query: str | None = None,
    ) -> dict:
        limit = _limit(limit, default=20)
        if offset < 0:
            raise ValueError("offset: не может быть отрицательным")
        normalization = _tags(tags)
        text = (query or "").strip() or None
        lessons = self.store.list(
            limit=limit, offset=offset, tags=normalization, query=text
        )
        return {
            "lessons": [lesson.as_dict() for lesson in lessons],
            "total": self.store.count(normalization, text),
            "all_lessons": self.store.count(),
            "limit": limit,
            "offset": offset,
            "query": text or "",
            "tags": list(normalization),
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
        oldest, newest = self.store.oldest_newest()
        return {
            "lessons": counts["lessons"],
            "db_path": str(self.store.path),
            "db_bytes": self.store.db_bytes(),
            "representations": counts,
            "revisions": self.store.revision_count(),
            "tags": len(self.store.tag_counts()),
            "oldest_created_at": oldest,
            "newest_created_at": newest,
            "avg_colbert_tokens": self.store.avg_colbert_tokens(),
            "embeddings_url": self.settings.embeddings_url,
            "colbert_max_tokens": self.settings.colbert_max_tokens,
            "candidate_limit": self.settings.candidate_limit,
            "rerank_limit": self.settings.rerank_limit,
        }

    # ---------- служебное ----------

    async def _encode(self, texts: list[str]) -> tuple[VectorSet, str]:
        vectors, mode = await self._encode_texts(texts, chunk=len(texts) or 1)
        return vectors[0], mode

    async def _encode_texts(
        self, texts: list[str], *, chunk: int = 128
    ) -> tuple[list[VectorSet], str]:
        """Посчитать представления пачками: вычислитель принимает не всё сразу."""
        vectors: list[VectorSet] = []
        modes: list[str] = []
        size = max(1, chunk)
        for start in range(0, len(texts), size):
            batch = texts[start : start + size]
            try:
                chunk_vectors, mode = await self.client.encode(
                    batch, max_length=self.settings.colbert_max_tokens
                )
            except EmbeddingsError as error:
                raise ValueError(
                    f"не удалось посчитать векторы: {error}. "
                    "Проверьте, что служба расчёта запущена и отвечает на /stats."
                ) from error
            vectors.extend(chunk_vectors)
            modes.append(mode)
        mode = modes[0] if modes and all(item == modes[0] for item in modes) else "+".join(
            dict.fromkeys(modes)
        )
        return vectors, mode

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
