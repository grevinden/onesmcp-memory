"""Смысловые операции памяти: добавить урок, найти, обновить, удалить.

Служба не хранит «просто текст»: у урока есть поля, а у полей — пределы.
Проверки здесь, а не в MCP-обёртке, чтобы одинаково работать и из тестов,
и из инструментов.
"""
from __future__ import annotations

import hashlib
import math
import time
from urllib.parse import urlsplit

import anyio

from . import __version__
from .config import Settings
from .models import Lesson, LessonInput, Link, VectorSet, embedding_text
from .search import (
    Candidate,
    Searcher,
    colbert_score,
    dense_score,
    query_tokens,
    sparse_score,
)
from .store import Store, has_token, utc_now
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


def _revision_lexical(
    revision: dict[str, object], tokens: tuple[str, ...]
) -> tuple[float, bool]:
    """Точные слова в прошлой версии: те же границы, что у текущих уроков."""
    if not tokens:
        return 0.0, False
    parts = [
        str(revision[field])
        for field in ("title", "lesson", "situation", "action", "outcome")
    ]
    parts.extend(str(tag) for tag in revision["tags"])  # type: ignore[union-attr]
    parts.extend(
        f"{item.get('description', '')} {item.get('url', '')}"
        for item in revision["links"]  # type: ignore[union-attr]
    )
    text = " ".join(parts).casefold()
    hits = sum(1 for token in tokens if has_token(text, token))
    return hits / len(tokens), hits == len(tokens)


SCORE_CHANNELS = ("dense", "sparse", "colbert", "lexical")
SCORE_KEYS = (*SCORE_CHANNELS, "rrf", "rerank")
RANK_KEYS = (*SCORE_CHANNELS, "rerank")


def _version_order(row: dict[str, object]) -> tuple[float, float, str]:
    """Порядок версий задаёт реранкер; при равенстве — RRF и свежесть даты."""
    scores = row["scores"]
    if not isinstance(scores, dict):
        return (float("-inf"), 0.0, "")
    rerank = scores.get("rerank")
    return (
        float("-inf") if rerank is None else float(rerank),
        float(scores.get("rrf") or 0.0),
        str(row["updated_at"]),
    )


def _number(value: object, *, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name}: ожидается число")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name}: нужно конечное число")
    return number


def _score_filters(value: dict[str, float] | None) -> dict[str, float]:
    """Нижние границы коэффициентов: версия проходит, если не ниже каждой."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("min_scores: ожидается объект {коэффициент: минимум}")
    cleaned: dict[str, float] = {}
    for key, raw in value.items():
        if key not in SCORE_KEYS:
            raise ValueError(
                f"min_scores: неизвестный коэффициент {key!r}; "
                f"допустимо: {', '.join(SCORE_KEYS)}"
            )
        cleaned[key] = _number(raw, name=f"min_scores[{key}]")
    return cleaned


def _rank_filters(value: dict[str, int] | None) -> dict[str, int]:
    """Верхние границы мест: версия проходит, если место не дальше каждой."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("max_ranks: ожидается объект {коэффициент: место}")
    cleaned: dict[str, int] = {}
    for key, raw in value.items():
        if key not in RANK_KEYS:
            raise ValueError(
                f"max_ranks: неизвестное место {key!r}; "
                f"допустимо: {', '.join(RANK_KEYS)}"
            )
        if isinstance(raw, bool) or not isinstance(raw, int):
            raise TypeError(f"max_ranks[{key}]: ожидается целое число")
        if raw < 1:
            raise ValueError(f"max_ranks[{key}]: место начинается с 1")
        cleaned[key] = raw
    return cleaned


def _passes(
    scores: dict[str, float | None],
    ranks: dict[str, int | None],
    min_scores: dict[str, float],
    max_ranks: dict[str, int],
) -> bool:
    """Проверка версии по фильтрам модели: и коэффициенты, и места."""
    for key, minimum in min_scores.items():
        value = scores.get(key)
        if value is None or float(value) < minimum:
            return False
    for key, limit in max_ranks.items():
        rank = ranks.get(key)
        if rank is None or int(rank) > limit:
            return False
    return True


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
            user_agent=settings.user_agent,
        )
        self.searcher = Searcher(self.store, settings)
        # Прошлые версии неизменяемы, поэтому их векторы можно кэшировать:
        # поиск не платит за них повторно, пока служба не перезапущена.
        self._revision_vectors: dict[int, VectorSet] = {}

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
        if existing is None:
            # Хеш мог быть посчитан прежней версией текста (до ссылок) или
            # переписан вручную. Сверяем содержимое, чтобы старый урок не
            # превратился в дубль с новым id.
            existing = self.store.find_same_content(item)
            if existing is not None:
                self.store.set_embed_hash(existing.id, digest)
        if existing is not None:
            return {
                "id": existing.id,
                "duplicate": True,
                "created": False,
                "message": "такой урок уже сохранён — ничего не добавлено",
                "representations": [],
            }
        vector, mode = await self._encode([embedding_text(item)])
        # Сосед по заголовку и выводу: не дубликат (остальные поля могли
        # отличаться), но агенту полезно знать, что рядом уже есть урок.
        similar = self.store.find_same_text(item.title, item.lesson)
        lesson_id = self.store.add(item, vector, digest)
        response = {
            "id": lesson_id,
            "duplicate": False,
            "created": True,
            "representations": list(vector.representations),
            "mode": mode,
            "colbert_tokens": len(vector.colbert or []),
        }
        if similar is not None:
            response["similar_to"] = similar.id
        return response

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
                "model": stats.get("model_name") or stats.get("model"),
                "capabilities": stats.get("capabilities") or [],
                "rerank": bool(stats.get("reranker_loaded"))
                and not stats.get("reranker_failed"),
                "warming": stats.get("warming"),
                "model_error": stats.get("model_error"),
            }
        )
        return payload

    # ---------- чтение ----------

    def get_lesson(
        self,
        lesson_id: int,
        *,
        include_history: bool = False,
        revision: int | None = None,
    ) -> dict:
        if revision is not None:
            if not isinstance(revision, int) or isinstance(revision, bool):
                raise TypeError("revision: ожидается целое число")
            payload = self.store.revision(lesson_id, revision)
            if payload is None:
                raise ValueError(f"версия {revision} урока {lesson_id} не найдена")
            return payload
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
        compact: bool = False,
    ) -> dict:
        limit = _limit(limit, default=20)
        if offset < 0:
            raise ValueError("offset: не может быть отрицательным")
        normalization = _tags(tags)
        text = (query or "").strip() or None
        lessons = self.store.list(
            limit=limit, offset=offset, tags=normalization, query=text
        )
        if compact:
            rows: list[dict[str, object]] = [
                {
                    "id": lesson.id,
                    "title": lesson.title,
                    "tags": list(lesson.tags),
                    "created_at": lesson.created_at,
                    "updated_at": lesson.updated_at,
                }
                for lesson in lessons
            ]
        else:
            rows = [lesson.as_dict() for lesson in lessons]
        return {
            "lessons": rows,
            "total": self.store.count(normalization, text),
            "all_lessons": self.store.count(),
            "limit": limit,
            "offset": offset,
            "query": text or "",
            "tags": list(normalization),
        }

    async def search(
        self,
        query: str,
        *,
        limit: int | None = None,
        tags: list[str] | None = None,
        compact: bool = False,
        min_scores: dict[str, float] | None = None,
        max_ranks: dict[str, int] | None = None,
    ) -> dict:
        query = _text(query, name="query", limit=MAX_QUERY, required=True)
        if limit is not None:
            limit = _limit(limit, default=5)
        score_filters = _score_filters(min_scores)
        rank_filters = _rank_filters(max_ranks)
        normalization = _tags(tags)
        tokens = tuple(query_tokens(query))
        vector, mode = await self._encode([query])
        payload: dict[str, object] = {
            "query": query,
            "mode": mode,
            "degraded": [],
            "results": [],
            "min_rerank": self.settings.min_rerank,
            "below_threshold": 0,
            "filtered": 0,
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
            lambda: self.searcher.rank(vector, normalization, tokens)
        )
        if ranked is None:
            payload["total_lessons"] = self.store.count()
            payload["candidates"] = 0
            # Фильтр по меткам — самый частый способ получить пустую выдачу
            # без единого кандидата: модель должна понять причину сразу.
            if normalization:
                payload["hint"] = (
                    "Ни у одного урока нет всех меток: "
                    + ", ".join(normalization)
                    + ". Список меток — memory_tags; или убери tags."
                )
            else:
                payload["hint"] = (
                    "Поиск не нашёл ни одного кандидата. Переформулируй запрос — "
                    "другие слова, точный термин или фраза."
                )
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
                        lexical=candidate.lexical,
                        rank_lexical=candidate.rank_lexical,
                        exact=candidate.exact,
                    )
                    for candidate in shortlist
                ]
        if compact:
            payload["min_rerank"] = self.settings.min_rerank
            results, below, filtered = await self._version_groups(
                shortlist,
                lessons,
                vector,
                query,
                tokens,
                degraded,
                min_scores=score_filters,
                max_ranks=rank_filters,
                limit=limit,
            )
            payload["results"] = results
            payload["below_threshold"] = below
            payload["filtered"] = filtered
            if not results:
                if filtered:
                    payload["hint"] = (
                        f"Фильтры отсеяли все версии ({filtered}): ослабь "
                        "min_scores и max_ranks или убери их."
                    )
                elif scores:
                    payload["hint"] = (
                        "Подходящих уроков нет: все версии ниже порога "
                        f"релевантности {self.settings.min_rerank}. Переформулируй "
                        "запрос — другие слова, точный термин или фраза; для обзора "
                        "темы листай memory_list_lessons."
                    )
            return payload

        # Панели нужен один урок на строку, поэтому здесь порог и порядок
        # считаются по верхней версии урока; агенту версии отдаёт compact.
        if scores:
            # Точное слово — сильнее смысловой близости: реранкер может
            # счесть редкий технический токен шумом, но урок с ним нужен.
            shortlist.sort(
                key=lambda item: (
                    item.exact,
                    item.rerank if item.rerank is not None else float("-inf"),
                    item.rrf,
                ),
                reverse=True,
            )
            threshold = self.settings.min_rerank
            kept = [
                candidate
                for candidate in shortlist
                if candidate.exact
                or (
                    candidate.rerank is not None
                    and candidate.rerank >= threshold
                )
            ]
            payload["min_rerank"] = threshold
            payload["below_threshold"] = len(shortlist) - len(kept)
            shortlist = kept
        chosen = shortlist if limit is None else shortlist[:limit]
        payload["results"] = [
            self._result(candidate, lessons.get(candidate.lesson_id))
            for candidate in chosen
        ]
        if scores and not payload["results"]:
            payload["hint"] = (
                "Подходящих уроков нет: все кандидаты ниже порога релевантности "
                f"{self.settings.min_rerank}. Переформулируй запрос — другие слова, "
                "точный термин или фраза; для обзора темы листай memory_list_lessons."
            )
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
            "min_rerank": self.settings.min_rerank,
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
        """Полный урок для панели: агент получает версии, а не урок."""
        payload = lesson.as_dict() if lesson is not None else {"id": candidate.lesson_id}
        payload["scores"] = {
            "dense": round(candidate.dense, 6),
            "sparse": round(candidate.sparse, 6),
            "colbert": None if candidate.colbert is None else round(candidate.colbert, 6),
            "lexical": round(candidate.lexical, 6),
            "rrf": round(candidate.rrf, 8),
            "rerank": None if candidate.rerank is None else round(candidate.rerank, 6),
        }
        payload["ranks"] = {
            "dense": candidate.rank_dense,
            "sparse": candidate.rank_sparse,
            "colbert": candidate.rank_colbert,
            "lexical": candidate.rank_lexical,
        }
        if candidate.exact:
            payload["exact_match"] = True
        return payload

    @staticmethod
    def _revision_text(revision: dict[str, object]) -> str:
        links = tuple(
            Link(
                url=str(item.get("url", "")),
                description=str(item.get("description", "")),
            )
            for item in revision["links"]  # type: ignore[union-attr]
        )
        return embedding_text(
            LessonInput(
                title=str(revision["title"]),
                lesson=str(revision["lesson"]),
                situation=str(revision["situation"]),
                action=str(revision["action"]),
                outcome=str(revision["outcome"]),
                tags=tuple(str(tag) for tag in revision["tags"]),  # type: ignore[union-attr]
                links=links,
            )
        )

    @staticmethod
    def _lesson_scores(candidate: Candidate) -> dict[str, float | None]:
        """Коэффициенты версии, которая лежит в самом уроке: из общего индекса."""
        return {
            "dense": round(candidate.dense, 6),
            "sparse": round(candidate.sparse, 6),
            "colbert": None if candidate.colbert is None else round(candidate.colbert, 6),
            "lexical": round(candidate.lexical, 6),
            "rrf": 0.0,
            "rerank": None if candidate.rerank is None else round(candidate.rerank, 6),
        }

    @staticmethod
    def _version_scores(
        revision: dict[str, object],
        vector: VectorSet | None,
        query: VectorSet,
        tokens: tuple[str, ...],
    ) -> tuple[dict[str, float | None], bool]:
        lexical, exact = _revision_lexical(revision, tokens)
        dense = sparse = colbert = None
        if vector is not None:
            dense = round(dense_score(vector.dense, query.dense), 6)
            sparse = round(
                sparse_score(
                    vector.sparse_indices,
                    vector.sparse_values,
                    query.sparse_indices,
                    query.sparse_values,
                ),
                6,
            )
            colbert_value = colbert_score(query.colbert, vector.colbert)
            colbert = None if colbert_value is None else round(colbert_value, 6)
        return (
            {
                "dense": dense,
                "sparse": sparse,
                "colbert": colbert,
                "lexical": round(lexical, 6),
                "rrf": 0.0,
                "rerank": None,
            },
            exact,
        )

    def _attach_rrf(self, rows: list[dict[str, object]]) -> None:
        """Все коэффициенты: RRF и места по каналам — уже по версиям."""
        channels = SCORE_CHANNELS
        for row in rows:
            row["ranks"] = {channel: None for channel in channels}
            scores = row["scores"]
            if isinstance(scores, dict):
                scores["rrf"] = 0.0
        for channel in channels:
            ranked: list[tuple[int, float]] = []
            for index, row in enumerate(rows):
                scores = row["scores"]
                if not isinstance(scores, dict):
                    continue
                value = scores.get(channel)
                if value is None:
                    continue
                # Точные слова — не «место среди нулей»: нет совпадения, нет и ранга.
                if channel == "lexical" and float(value) <= 0.0:
                    continue
                ranked.append((index, float(value)))
            ranked.sort(key=lambda item: -item[1])
            for rank, (index, _value) in enumerate(ranked, start=1):
                row = rows[index]
                ranks = row["ranks"]
                scores = row["scores"]
                if isinstance(ranks, dict) and isinstance(scores, dict):
                    ranks[channel] = rank
                    scores["rrf"] = float(scores["rrf"]) + 1.0 / (
                        self.settings.rrf_k + rank
                    )
        for row in rows:
            scores = row["scores"]
            if isinstance(scores, dict):
                scores["rrf"] = round(float(scores["rrf"]), 8)

    @staticmethod
    def _attach_rerank_rank(rows: list[dict[str, object]]) -> None:
        """Место по реранкеру: им же задан порядок версий в выдаче."""
        for rank, row in enumerate(
            sorted(rows, key=_version_order, reverse=True), start=1
        ):
            scores = row["scores"]
            ranks = row["ranks"]
            if (
                isinstance(scores, dict)
                and isinstance(ranks, dict)
                and scores.get("rerank") is not None
            ):
                ranks["rerank"] = rank

    async def _version_groups(
        self,
        chosen: list[Candidate],
        lessons: dict[int, Lesson | None],
        query: VectorSet,
        query_text: str,
        tokens: tuple[str, ...],
        degraded: list[str],
        *,
        min_scores: dict[str, float],
        max_ranks: dict[str, int],
        limit: int | None,
    ) -> tuple[list[dict[str, object]], int, int]:
        """Урок — корень, его версии — вложенный список по реранкеру.

        Ни одна версия не объявлена главной: урок попадает в выборку по
        сохранённому тексту, а дальше отдаются все его версии, которые проходят
        порог релевантности и фильтры модели. Реранкер оценивает каждую версию
        против запроса и задаёт порядок; остальные коэффициенты остаются.
        """
        entries: list[tuple[Candidate, Lesson, dict[str, object] | None]] = []
        revision_texts: dict[int, str] = {}
        for candidate in chosen:
            lesson = lessons.get(candidate.lesson_id)
            if lesson is None:
                continue
            entries.append((candidate, lesson, None))
            for revision in self.store.revisions(candidate.lesson_id):
                revision_id = int(revision["id"])
                revision_texts[revision_id] = self._revision_text(revision)
                entries.append((candidate, lesson, revision))
        if not entries:
            return [], 0, 0

        missing: list[dict[str, object]] = []
        texts: list[str] = []
        vectors: dict[int, VectorSet] = {}
        for _candidate, _lesson, revision in entries:
            if revision is None:
                continue
            revision_id = int(revision["id"])
            cached = self._revision_vectors.get(revision_id)
            if cached is not None:
                vectors[revision_id] = cached
            else:
                missing.append(revision)
                texts.append(revision_texts[revision_id])
        if texts:
            try:
                encoded, _mode = await self._encode_texts(texts)
            except ValueError as error:
                degraded.append(f"versions: прошлые версии без векторов: {error}")
            else:
                for revision, vector in zip(missing, encoded, strict=True):
                    revision_id = int(revision["id"])
                    vectors[revision_id] = vector
                    self._revision_vectors[revision_id] = vector

        has_revisions = any(revision is not None for _c, _l, revision in entries)
        reranked: dict[str, float] = {}
        if has_revisions:
            # Переранжируем только прошлые версии: живой урок уже оценён общим
            # проходом, его текст тот же. Так поиск платит за историю, а не
            # пересчитывает заново всю верхушку.
            pairs: list[tuple[str, str]] = []
            for _candidate, _lesson, revision in entries:
                if revision is None:
                    continue
                revision_id = int(revision["id"])
                pairs.append((f"r{revision_id}", revision_texts[revision_id]))
            scores, reason = await self.client.rerank(query_text, pairs)
            if scores is None:
                degraded.append(f"versions rerank: {reason}")
            else:
                reranked = {
                    identifier: float(score)
                    for (identifier, _text), score in zip(pairs, scores, strict=True)
                }

        rows: list[dict[str, object]] = []
        for candidate, lesson, revision in entries:
            if revision is None:
                row_scores = self._lesson_scores(candidate)
                row: dict[str, object] = {
                    "lesson_id": lesson.id,
                    "revision": None,
                    "title": lesson.title,
                    "tags": list(lesson.tags),
                    "created_at": lesson.created_at,
                    "updated_at": lesson.updated_at,
                    "archived_at": None,
                    "scores": row_scores,
                }
                if candidate.exact:
                    row["exact_match"] = True
            else:
                revision_id = int(revision["id"])
                row_scores, exact = self._version_scores(
                    revision, vectors.get(revision_id), query, tokens
                )
                combined = reranked.get(f"r{revision_id}")
                if combined is not None:
                    row_scores["rerank"] = round(combined, 6)
                row = {
                    "lesson_id": lesson.id,
                    "revision": revision_id,
                    "title": str(revision["title"]),
                    "tags": list(revision["tags"]),  # type: ignore[arg-type]
                    "created_at": revision["created_at"],
                    "updated_at": revision["updated_at"],
                    "archived_at": revision["archived_at"],
                    "scores": row_scores,
                }
                if exact:
                    row["exact_match"] = True
            rows.append(row)
        self._attach_rrf(rows)
        self._attach_rerank_rank(rows)

        threshold = self.settings.min_rerank
        admitted: list[dict[str, object]] = []
        below = 0
        for row in rows:
            scores = row["scores"]
            rerank = scores.get("rerank") if isinstance(scores, dict) else None
            if row.get("exact_match") or rerank is None or float(rerank) >= threshold:
                admitted.append(row)
            else:
                below += 1
        kept: list[dict[str, object]] = []
        for row in admitted:
            scores = row["scores"]
            ranks = row["ranks"]
            if (
                isinstance(scores, dict)
                and isinstance(ranks, dict)
                and _passes(scores, ranks, min_scores, max_ranks)
            ):
                kept.append(row)
        filtered = len(admitted) - len(kept)

        kept.sort(key=_version_order, reverse=True)
        grouped: dict[int, list[dict[str, object]]] = {}
        for row in kept:
            lesson_id = int(row.pop("lesson_id"))
            grouped.setdefault(lesson_id, []).append(row)
        items = list(grouped.items())
        if limit is not None:
            items = items[:limit]
        return (
            [
                {"lesson_id": lesson_id, "versions": versions}
                for lesson_id, versions in items
            ],
            below,
            filtered,
        )


def _limit(value: int, *, default: int) -> int:
    if value is None:
        return default
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError("limit: ожидается целое число")
    if not 1 <= value <= MAX_LIMIT:
        raise ValueError(f"limit: допустимо 1…{MAX_LIMIT}")
    return value
