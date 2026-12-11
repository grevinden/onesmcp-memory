"""Хранилище уроков: SQLite и векторы в BLOB.

Векторы лежат рядом с текстом, а не в отдельном индексе: уроков тысячи, а не
миллионы, и целостность «текст + его представления» важнее скорости записи.
Dense хранится как float32, ColBERT — как float16: полтора-два знака точности
для ранжирования достаточно, а объём вдвое меньше. Sparse — JSON: весов
немного, зато формат читаем глазами.
"""
from __future__ import annotations

import json
import os
import re
import sqlite3
import threading
from collections.abc import Iterable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

from .models import Lesson, LessonInput, Link, VectorSet

SCHEMA_VERSION = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    title TEXT NOT NULL,
    situation TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT '',
    lesson TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT '',  -- legacy 0.3.0: не читается и не пишется
    links TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    embed_hash TEXT NOT NULL,
    representations TEXT NOT NULL,
    dense BLOB NOT NULL,
    sparse TEXT NOT NULL,
    colbert BLOB,
    colbert_tokens INTEGER NOT NULL DEFAULT 0,
    colbert_dim INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_lessons_embed_hash ON lessons(embed_hash);
CREATE INDEX IF NOT EXISTS idx_lessons_updated ON lessons(updated_at DESC, id DESC);
CREATE TABLE IF NOT EXISTS lesson_revisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    lesson_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    situation TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT '',
    lesson TEXT NOT NULL,
    tags TEXT NOT NULL DEFAULT '[]',
    source TEXT NOT NULL DEFAULT '',  -- legacy 0.3.0: не читается и не пишется
    links TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    archived_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_revisions_lesson
    ON lesson_revisions(lesson_id, archived_at DESC);
"""


def utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


_TEXT_FIELDS = ("title", "lesson", "situation", "action", "outcome", "tags", "links")


def _like_pattern(value: str) -> str:
    """Шаблон LIKE с экранированием: пользователь вводит текст, не спецсимволы."""
    escaped = value.casefold().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


def has_token(text: object, token: object) -> int:
    """Токен как отдельное слово, а не подстрока: ``pwd`` не найдётся в ``sqlpwd``."""
    if not isinstance(text, str) or not isinstance(token, str) or not token:
        return 0
    pattern = r"(?<!\w)" + re.escape(token) + r"(?!\w)"
    return 1 if re.search(pattern, text) else 0


def links_text(raw: object) -> str:
    """Текст ссылок без служебных ключей JSON: те же слова, что у версии."""
    if not isinstance(raw, str) or not raw:
        return ""
    try:
        items = json.loads(raw)
    except ValueError:
        return ""
    if not isinstance(items, list):
        return ""
    parts: list[str] = []
    for item in items:
        if isinstance(item, dict):
            parts.append(str(item.get("description", "")))
            parts.append(str(item.get("url", "")))
    return " ".join(part for part in parts if part)


class Store:
    """Потокобезопасное хранилище: одно соединение под замком.

    MCP-сервер может звать инструменты из разных задач, поэтому соединение
    открыто с ``check_same_thread=False``, а все обращения идут под замком.
    Операции короткие; тяжёлый поиск считает ``search.py`` вне замка.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        if str(self.path) != ":memory:":
            self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._con = sqlite3.connect(str(self.path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        # SQLite lower() знает только ASCII: для кириллицы регистр не сложить.
        # Своя функция делает сравнение меток регистронезависимым по-настоящему.
        self._con.create_function(
            "casefold",
            1,
            lambda value: value.casefold() if isinstance(value, str) else value,
            deterministic=True,
        )
        # Точное совпадение слов ищется в Python: LIKE не умеет границы слова
        # для кириллицы, а подстрока даёт ложные попадания.
        self._con.create_function("has_token", 2, has_token, deterministic=True)
        # Ссылки в JSON содержат ключи "url"/"description": для поиска слов
        # берём только значения, иначе живой урок и его версия ищутся по-разному.
        self._con.create_function("links_text", 1, links_text, deterministic=True)
        self._con.execute("PRAGMA journal_mode=WAL")
        self._con.execute("PRAGMA synchronous=NORMAL")
        self._con.execute("PRAGMA busy_timeout=5000")
        self._version = 0
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            version = self._con.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"база {self.path} новее службы: схема {version}, "
                    f"поддерживается {SCHEMA_VERSION}"
                )
            self._con.executescript(_SCHEMA)
            # Базы версий 1–2 приходят без колонки links: CREATE TABLE IF NOT
            # EXISTS её не добавит, поэтому миграция — явная и проверяемая.
            self._ensure_column("lessons", "links", "TEXT NOT NULL DEFAULT '[]'")
            self._ensure_column(
                "lesson_revisions", "links", "TEXT NOT NULL DEFAULT '[]'"
            )
            self._con.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._con.commit()

    def _ensure_column(self, table: str, column: str, definition: str) -> None:
        columns = {
            row["name"]
            for row in self._con.execute(f"PRAGMA table_info({table})").fetchall()
        }
        if column not in columns:
            self._con.execute(
                f"ALTER TABLE {table} ADD COLUMN {column} {definition}"
            )

    @property
    def version(self) -> int:
        """Счётчик изменений: по нему кэш поиска понимает, что устарел."""
        return self._version

    def close(self) -> None:
        with self._lock:
            self._con.close()

    # ---------- запись ----------

    def add(self, lesson: LessonInput, vector: VectorSet, embed_hash: str) -> int:
        now = utc_now()
        with self._lock:
            cursor = self._con.execute(
                """
                INSERT INTO lessons (
                    title, situation, action, outcome, lesson, tags, links,
                    created_at, updated_at, embed_hash, representations,
                    dense, sparse, colbert, colbert_tokens, colbert_dim
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                self._row_values(lesson, vector, embed_hash, now),
            )
            self._con.commit()
            self._version += 1
            return int(cursor.lastrowid)

    def update(
        self, lesson_id: int, lesson: LessonInput, vector: VectorSet, embed_hash: str
    ) -> bool:
        now = utc_now()
        values = self._row_values(lesson, vector, embed_hash, now)
        # created_at (values[7]) при обновлении не трогаем: дата создания
        # остаётся прежней, меняется только updated_at (values[8]).
        update_values = (*values[:7], *values[8:], lesson_id)
        with self._lock:
            current = self._con.execute(
                "SELECT * FROM lessons WHERE id = ?", (lesson_id,)
            ).fetchone()
            if current is None:
                return False
            # Прошлая версия уходит в историю: у правки остаётся дата, а не
            # только номер. История читается из lesson_revisions.
            self._archive(current, now)
            cursor = self._con.execute(
                """
                UPDATE lessons SET
                    title = ?, situation = ?, action = ?, outcome = ?, lesson = ?,
                    tags = ?, links = ?, updated_at = ?, embed_hash = ?,
                    representations = ?, dense = ?, sparse = ?, colbert = ?,
                    colbert_tokens = ?, colbert_dim = ?
                WHERE id = ?
                """,
                update_values,
            )
            if cursor.rowcount == 0:
                return False
            self._con.commit()
            self._version += 1
            return True

    def _archive(self, row: sqlite3.Row, archived_at: str) -> None:
        self._con.execute(
            """
            INSERT INTO lesson_revisions (
                lesson_id, title, situation, action, outcome, lesson, tags,
                links, created_at, updated_at, archived_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(row["id"]),
                row["title"],
                row["situation"],
                row["action"],
                row["outcome"],
                row["lesson"],
                row["tags"],
                row["links"],
                row["created_at"],
                row["updated_at"],
                archived_at,
            ),
        )

    def delete(self, lesson_id: int) -> bool:
        with self._lock:
            cursor = self._con.execute("DELETE FROM lessons WHERE id = ?", (lesson_id,))
            if cursor.rowcount == 0:
                return False
            self._con.execute(
                "DELETE FROM lesson_revisions WHERE lesson_id = ?", (lesson_id,)
            )
            self._con.commit()
            self._version += 1
            return True

    @staticmethod
    def _row_values(
        lesson: LessonInput, vector: VectorSet, embed_hash: str, now: str
    ) -> tuple[object, ...]:
        dense = np.asarray(vector.dense, dtype="<f4")
        if dense.ndim != 1 or dense.size == 0:
            raise ValueError("dense-вектор пуст")
        if not np.all(np.isfinite(dense)):
            raise ValueError("dense-вектор содержит нечисловые значения")
        colbert = None
        tokens = 0
        dim = 0
        if vector.colbert:
            matrix = np.asarray(vector.colbert, dtype="<f4")
            if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
                raise ValueError("ColBERT-матрица пуста")
            if not np.all(np.isfinite(matrix)):
                raise ValueError("ColBERT-матрица содержит нечисловые значения")
            tokens, dim = matrix.shape
            colbert = matrix.astype("<f2").tobytes()
        sparse = json.dumps(
            {
                "indices": [int(i) for i in vector.sparse_indices],
                "values": [float(v) for v in vector.sparse_values],
            },
            separators=(",", ":"),
        )
        return (
            lesson.title,
            lesson.situation,
            lesson.action,
            lesson.outcome,
            lesson.lesson,
            json.dumps(list(lesson.tags), ensure_ascii=False),
            json.dumps([link.as_dict() for link in lesson.links], ensure_ascii=False),
            now,
            now,
            embed_hash,
            ",".join(vector.representations),
            dense.tobytes(),
            sparse,
            colbert,
            tokens,
            dim,
        )

    # ---------- чтение ----------

    def _lesson(self, row: sqlite3.Row) -> Lesson:
        return Lesson(
            id=int(row["id"]),
            title=row["title"],
            situation=row["situation"],
            action=row["action"],
            outcome=row["outcome"],
            lesson=row["lesson"],
            tags=tuple(json.loads(row["tags"])),
            links=tuple(
                Link(url=item.get("url", ""), description=item.get("description", ""))
                for item in json.loads(row["links"] or "[]")
            ),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get(self, lesson_id: int) -> Lesson | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM lessons WHERE id = ?", (lesson_id,)
            ).fetchone()
        return self._lesson(row) if row else None

    def find_by_hash(self, embed_hash: str) -> Lesson | None:
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM lessons WHERE embed_hash = ? ORDER BY id LIMIT 1",
                (embed_hash,),
            ).fetchone()
        return self._lesson(row) if row else None

    def find_same_content(self, lesson: LessonInput) -> Lesson | None:
        """Найти урок с тем же содержимым, даже если хеш у него устарел.

        ``embed_hash`` считается по тексту, который уходил в модель. Этот
        текст менялся между версиями (например, со ссылками), поэтому у старых
        записей хеш может не совпадать с текущим. Сравнение по полям — вторая
        линия: метки и ссылки считаются множествами, их порядок не важен.
        """
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM lessons WHERE title = ? AND lesson = ? "
                "AND situation = ? AND action = ? AND outcome = ? ORDER BY id",
                (
                    lesson.title,
                    lesson.lesson,
                    lesson.situation,
                    lesson.action,
                    lesson.outcome,
                ),
            ).fetchall()
        tags = sorted(tag.casefold() for tag in lesson.tags)
        links = sorted((link.url, link.description) for link in lesson.links)
        for row in rows:
            candidate = self._lesson(row)
            if (
                sorted(tag.casefold() for tag in candidate.tags) == tags
                and sorted((link.url, link.description) for link in candidate.links)
                == links
            ):
                return candidate
        return None

    def set_embed_hash(self, lesson_id: int, embed_hash: str) -> None:
        """Обновить устаревший хеш: содержимое совпало, векторы те же."""
        with self._lock:
            self._con.execute(
                "UPDATE lessons SET embed_hash = ? WHERE id = ?",
                (embed_hash, lesson_id),
            )
            self._con.commit()

    def find_same_text(self, title: str, lesson: str) -> Lesson | None:
        """Урок с тем же заголовком и выводом: повод проверить, не правка ли это.

        Не дубликат: остальные поля (ситуация, действие, результат, метки,
        ссылки) могли отличаться, и это законный отдельный урок. Но агент
        должен увидеть соседа, а не узнать о нём только после чтения базы.
        """
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM lessons WHERE title = ? AND lesson = ? "
                "ORDER BY id LIMIT 1",
                (title.strip(), lesson.strip()),
            ).fetchone()
        return self._lesson(row) if row else None

    def _filter(
        self, tags: Iterable[str] | None, query: str | None
    ) -> tuple[str, list[object]]:
        conditions: list[str] = []
        params: list[object] = []
        for tag in tags or ():
            conditions.append(
                "EXISTS (SELECT 1 FROM json_each(lessons.tags) "
                "WHERE casefold(json_each.value) = casefold(?))"
            )
            params.append(tag)
        if query:
            pattern = _like_pattern(query)
            conditions.append(
                "("
                + " OR ".join(
                    f"casefold(lessons.{field}) LIKE ? ESCAPE '\\'"
                    for field in _TEXT_FIELDS
                )
                + ")"
            )
            params.extend([pattern] * len(_TEXT_FIELDS))
        if not conditions:
            return "", []
        return " WHERE " + " AND ".join(conditions), params

    def list(
        self,
        *,
        limit: int = 20,
        offset: int = 0,
        tags: Iterable[str] | None = None,
        query: str | None = None,
    ) -> list[Lesson]:
        where, params = self._filter(tags, query)
        sql = "SELECT * FROM lessons" + where
        sql += " ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._lock:
            rows = self._con.execute(sql, params).fetchall()
        return [self._lesson(row) for row in rows]

    def all_lessons(self) -> list[Lesson]:
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM lessons ORDER BY created_at, id"
            ).fetchall()
        return [self._lesson(row) for row in rows]

    def count(
        self,
        tags: Iterable[str] | None = None,
        query: str | None = None,
    ) -> int:
        where, params = self._filter(tags, query)
        with self._lock:
            return int(
                self._con.execute("SELECT COUNT(*) FROM lessons" + where, params).fetchone()[0]
            )

    def lexical_hits(self, tokens: Iterable[str]) -> dict[int, int]:
        """Сколько токенов запроса встречается в уроке отдельными словами."""
        unique = [token.casefold() for token in tokens if token]
        if not unique:
            return {}
        text = " || ' ' || ".join(
            "COALESCE(links_text(lessons.links), '')"
            if field == "links"
            else f"COALESCE(lessons.{field}, '')"
            for field in _TEXT_FIELDS
        )
        counts: dict[int, int] = {}
        with self._lock:
            for token in unique:
                rows = self._con.execute(
                    f"SELECT id FROM lessons WHERE has_token(casefold({text}), ?)",
                    (token,),
                ).fetchall()
                for row in rows:
                    counts[row["id"]] = counts.get(row["id"], 0) + 1
        return counts

    def revisions(self, lesson_id: int) -> list[dict[str, object]]:
        """Прошлые версии урока: свежая правка сверху, с датой замены."""
        with self._lock:
            rows = self._con.execute(
                "SELECT * FROM lesson_revisions WHERE lesson_id = ? "
                "ORDER BY archived_at DESC, id DESC",
                (lesson_id,),
            ).fetchall()
        return [self._revision(row) for row in rows]

    def revision(self, lesson_id: int, revision_id: int) -> dict[str, object] | None:
        """Одна прошлая версия: id версии глобальный, но проверяем урок."""
        with self._lock:
            row = self._con.execute(
                "SELECT * FROM lesson_revisions WHERE id = ? AND lesson_id = ?",
                (revision_id, lesson_id),
            ).fetchone()
        return self._revision(row) if row else None

    @staticmethod
    def _revision(row: sqlite3.Row) -> dict[str, object]:
        return {
            "id": int(row["id"]),
            "revision": int(row["id"]),
            "lesson_id": int(row["lesson_id"]),
            "title": row["title"],
            "situation": row["situation"],
            "action": row["action"],
            "outcome": row["outcome"],
            "lesson": row["lesson"],
            "tags": list(json.loads(row["tags"])),
            "links": list(json.loads(row["links"] or "[]")),
            "created_at": row["created_at"],
            "updated_at": row["updated_at"],
            "archived_at": row["archived_at"],
        }

    def revision_count(self) -> int:
        with self._lock:
            return int(
                self._con.execute("SELECT COUNT(*) FROM lesson_revisions").fetchone()[0]
            )

    def tag_counts(self) -> list[dict[str, object]]:
        """Метки с количеством уроков; регистр сравнивается через casefold."""
        with self._lock:
            rows = self._con.execute("SELECT tags FROM lessons").fetchall()
        counts: dict[str, list[object]] = {}
        for row in rows:
            for tag in json.loads(row["tags"]):
                key = tag.casefold()
                if key not in counts:
                    counts[key] = [tag, 0]
                counts[key][1] = int(counts[key][1]) + 1
        result = [
            {"name": str(name), "count": int(count)}
            for name, count in counts.values()
        ]
        result.sort(key=lambda item: (-item["count"], str(item["name"]).casefold()))
        return result

    def oldest_newest(self) -> tuple[str | None, str | None]:
        with self._lock:
            row = self._con.execute(
                "SELECT MIN(created_at), MAX(created_at) FROM lessons"
            ).fetchone()
        return (row[0], row[1])

    def avg_colbert_tokens(self) -> float:
        with self._lock:
            row = self._con.execute(
                "SELECT AVG(colbert_tokens) FROM lessons WHERE colbert_tokens > 0"
            ).fetchone()
        return round(float(row[0]), 1) if row[0] is not None else 0.0

    def representation_counts(self) -> dict[str, int]:
        with self._lock:
            row = self._con.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    SUM(CASE WHEN dense IS NOT NULL AND length(dense) > 0
                        THEN 1 ELSE 0 END) AS dense,
                    SUM(CASE WHEN sparse IS NOT NULL AND sparse != ''
                        THEN 1 ELSE 0 END) AS sparse,
                    SUM(CASE WHEN colbert IS NOT NULL
                        THEN 1 ELSE 0 END) AS colbert
                FROM lessons
                """
            ).fetchone()
        return {
            "lessons": int(row["total"] or 0),
            "dense": int(row["dense"] or 0),
            "sparse": int(row["sparse"] or 0),
            "colbert": int(row["colbert"] or 0),
        }

    def db_bytes(self) -> int:
        if str(self.path) == ":memory:":
            return 0
        total = 0
        for suffix in ("", "-wal", "-shm"):
            candidate = Path(str(self.path) + suffix)
            if candidate.exists():
                total += os.path.getsize(candidate)
        return total

    # ---------- векторы для поиска ----------

    def load_index(self) -> tuple[np.ndarray, np.ndarray, list[tuple], list[tuple[str, ...]]]:
        """Все dense и sparse разом: они маленькие, иных путей нет.

        Возвращает ``(ids, dense, sparse, tags)``; ColBERT сюда не входит —
        он тяжёлый и читается только для отобранных кандидатов.
        """
        with self._lock:
            rows = self._con.execute(
                "SELECT id, dense, sparse, tags FROM lessons ORDER BY id"
            ).fetchall()
        ids = np.empty(len(rows), dtype=np.int64)
        tags: list[tuple[str, ...]] = []
        sparse: list[tuple[np.ndarray, np.ndarray]] = []
        dense_rows: list[np.ndarray] = []
        for position, row in enumerate(rows):
            ids[position] = int(row["id"])
            dense_rows.append(np.frombuffer(row["dense"], dtype="<f4"))
            parsed = json.loads(row["sparse"])
            sparse.append(
                (
                    np.asarray(parsed["indices"], dtype=np.int64),
                    np.asarray(parsed["values"], dtype=np.float32),
                )
            )
            tags.append(tuple(json.loads(row["tags"])))
        if dense_rows:
            dense = np.vstack(dense_rows)
        else:
            dense = np.empty((0, 0), dtype=np.float32)
        return ids, dense, sparse, tags

    def load_colbert(self, ids: Iterable[int]) -> dict[int, np.ndarray | None]:
        wanted = [int(value) for value in ids]
        if not wanted:
            return {}
        marks = ",".join("?" for _ in wanted)
        with self._lock:
            rows = self._con.execute(
                f"SELECT id, colbert, colbert_tokens, colbert_dim "
                f"FROM lessons WHERE id IN ({marks})",
                wanted,
            ).fetchall()
        result: dict[int, np.ndarray | None] = {}
        for row in rows:
            blob = row["colbert"]
            tokens = int(row["colbert_tokens"])
            dim = int(row["colbert_dim"])
            if blob is None or tokens == 0 or dim == 0:
                result[int(row["id"])] = None
                continue
            result[int(row["id"])] = (
                np.frombuffer(blob, dtype="<f2").reshape(tokens, dim).astype(np.float32)
            )
        return result

    def text_for(self, lesson: Lesson) -> str:
        """Тот же текст, что уходил в модель: по нему считает реранкер."""
        from .models import embedding_text

        return embedding_text(
            LessonInput(
                title=lesson.title,
                lesson=lesson.lesson,
                situation=lesson.situation,
                action=lesson.action,
                outcome=lesson.outcome,
                tags=lesson.tags,
                links=lesson.links,
            )
        )
