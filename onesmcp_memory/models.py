"""Модель урока и векторы: то, что служба хранит и отдаёт.

Урок — не свободный текст, а пять коротких полей. Так его проще и искать,
и показывать агенту: ситуация отличается от вывода, а действие — от
результата. Пустые поля допустимы: минимальный урок — заголовок и вывод.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Link:
    """Связанный интернет-ресурс: адрес и короткое описание, что там."""

    url: str
    description: str = ""

    def as_dict(self) -> dict[str, str]:
        return {"url": self.url, "description": self.description}


@dataclass(frozen=True)
class LessonInput:
    """Урок до сохранения: без id и времени, векторы считает служба."""

    title: str
    lesson: str
    situation: str = ""
    action: str = ""
    outcome: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)
    links: tuple[Link, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class Lesson:
    """Сохранённый урок вместе со служебными полями."""

    id: int
    title: str
    lesson: str
    situation: str
    action: str
    outcome: str
    tags: tuple[str, ...]
    created_at: str
    updated_at: str
    links: tuple[Link, ...] = field(default_factory=tuple)

    def as_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "title": self.title,
            "lesson": self.lesson,
            "situation": self.situation,
            "action": self.action,
            "outcome": self.outcome,
            "tags": list(self.tags),
            "links": [link.as_dict() for link in self.links],
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }


@dataclass(frozen=True)
class VectorSet:
    """Представления одного текста.

    ``colbert`` может быть ``None``: служба расчёта может быть старой и
    мультивектор не отдавать. Это не ошибка, но поиск тогда честно сообщает,
    что работал без ColBERT.
    """

    dense: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    colbert: list[list[float]] | None = None

    @property
    def representations(self) -> tuple[str, ...]:
        """Что реально посчитано: пустой sparse не выдаётся за сохранённый."""
        names = ["dense"]
        if self.sparse_indices:
            names.append("sparse")
        if self.colbert:
            names.append("colbert")
        return tuple(names)


def embedding_text(lesson: LessonInput) -> str:
    """Текст, который уходит в модель: поля подписаны, чтобы не смешались.

    Подписи важны: без них «ошибка проведения» из ситуации и «проверить
    склад» из действия сливаются в один поток, и модель теряет, что к чему.
    """
    parts = [lesson.title]
    if lesson.situation:
        parts.append(f"Ситуация: {lesson.situation}")
    if lesson.action:
        parts.append(f"Действие: {lesson.action}")
    if lesson.outcome:
        parts.append(f"Результат: {lesson.outcome}")
    parts.append(f"Урок: {lesson.lesson}")
    if lesson.links:
        materials = []
        for link in lesson.links:
            materials.append(
                f"{link.description} — {link.url}" if link.description else link.url
            )
        parts.append("Ссылки: " + "; ".join(materials))
    if lesson.tags:
        parts.append("Метки: " + ", ".join(lesson.tags))
    return "\n".join(parts)
