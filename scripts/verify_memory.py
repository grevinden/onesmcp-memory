"""Живая проверка памяти на настоящей модели: уроки, перефразы, три представления.

Скрипт не поднимает MCP-транспорт: он проверяет смысловую часть службы против
живой службы расчёта (``/encode_colbert`` и ``/rerank``). Уроки кладутся в
память в процессе, база по умолчанию — в памяти.

Запуск::

    uv run python scripts/verify_memory.py --url http://127.0.0.1:60175

Код возврата 1 — проверка не прошла; сообщения печатаются по-русски.
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from onesmcp_memory.config import Settings
from onesmcp_memory.service import MemoryService

LESSONS = [
    {
        "title": "Правка расширения 1С не видна в базе",
        "situation": "Изменил модуль формы в расширении, а в базе поведение прежнее.",
        "action": "Собрал .cfe заново и обновил расширение в базе.",
        "outcome": "Изменения появились.",
        "lesson": "После правки расширения пересобрать .cfe и обновить его в базе, "
        "иначе база работает со старой сборкой.",
        "tags": ["1С", "расширения"],
        "source": "живая проверка",
    },
    {
        "title": "Документ не проводится из-за пустого склада",
        "situation": "Проведение документа падает без внятной ошибки.",
        "action": "Открыл реквизиты и увидел незаполненный склад.",
        "outcome": "После заполнения склада документ провёлся.",
        "lesson": "Перед проведением проверять заполнение склада: пустой склад — "
        "частая причина отказа без пояснения.",
        "tags": ["1С", "проведение"],
        "source": "живая проверка",
    },
    {
        "title": "Docker-образ не видит файл, хотя он есть в папке",
        "situation": "Сборка проходит, но внутри контейнера нужного файла нет.",
        "action": "Проверил .dockerignore и увидел, что файл туда попал по маске.",
        "outcome": "Убрал маску, пересобрал образ — файл появился.",
        "lesson": "Если файла нет в контейнере, сначала смотреть .dockerignore, "
        "а не Dockerfile.",
        "tags": ["docker"],
        "source": "живая проверка",
    },
    {
        "title": "Тест провайдера падает при ответе 402",
        "situation": "Живой тест RouterAI вернул HTTP 402.",
        "action": "Проверил баланс: он отрицательный. Заглушку не ставил.",
        "outcome": "Тест честно падает, пока баланс не пополнен.",
        "lesson": "402 — внешнее состояние, а не ошибка кода: не подменять ответ "
        "заглушкой и не прятать падение теста.",
        "tags": ["routerai", "тесты"],
        "source": "живая проверка",
    },
    {
        "title": "Замок расчёта завис и держит очередь",
        "situation": "onesmcp_gpu_lock_ttl истёк, но запросы стоят в очереди.",
        "action": "Увеличил TTL и проверил, что процесс не завис.",
        "outcome": "Очередь пошла.",
        "lesson": "onesmcp_gpu_lock_ttl должен переживать самый длинный батч; "
        "если очередь стоит дольше, искать зависший процесс.",
        "tags": ["вычислитель"],
        "source": "живая проверка",
    },
]

QUERIES = [
    (
        "поправил форму в расширении, а в базе всё по-старому",
        "Правка расширения 1С не видна в базе",
    ),
    ("документ не проводится, причина непонятна", "Документ не проводится из-за пустого склада"),
    (
        "в контейнере нет файла, хотя в проекте он есть",
        "Docker-образ не видит файл, хотя он есть в папке",
    ),
    (
        "провайдер ответил 402 во время живого теста",
        "Тест провайдера падает при ответе 402",
    ),
    ("onesmcp_gpu_lock_ttl", "Замок расчёта завис и держит очередь"),
]


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:60175")
    args = parser.parse_args()

    settings = Settings(
        db_path=":memory:",
        embeddings_url=args.url,
        colbert_max_tokens=512,
        candidate_limit=50,
        colbert_limit=20,
        rerank_limit=5,
    )
    service = MemoryService(settings)
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        print(("ok   " if condition else "FAIL ") + message)
        if not condition:
            failures.append(message)

    try:
        ids: dict[str, int] = {}
        for lesson in LESSONS:
            added = await service.add_lesson(**lesson)
            ids[lesson["title"]] = added["id"]
            check(not added["duplicate"], f"урок «{lesson['title']}» добавлен")
            check(
                added["representations"] == ["dense", "sparse", "colbert"],
                f"  представления: {added['representations']}, "
                f"токенов ColBERT {added['colbert_tokens']}",
            )

        duplicate = await service.add_lesson(**LESSONS[0])
        check(
            duplicate["duplicate"] is True and duplicate["id"] == ids[LESSONS[0]["title"]],
            "повторный урок не создаёт дубль",
        )

        for query, expected_title in QUERIES:
            result = await service.search(query, limit=3)
            check(result["mode"] == "dense+sparse+colbert+rerank", f"«{query}»: режим {result['mode']}")
            check(result["degraded"] == [], f"«{query}»: деградации нет {result['degraded']}")
            if not result["results"]:
                check(False, f"«{query}»: пустая выдача")
                continue
            top = result["results"][0]
            check(
                top["id"] == ids[expected_title],
                f"«{query}»: первым {top['title']!r}",
            )
            if len(result["results"]) >= 2:
                second = result["results"][1]["scores"]["colbert"]
                top_colbert = result["results"][0]["scores"]["colbert"]
                if second is not None and top_colbert is not None:
                    check(
                        top_colbert > second,
                        f"  ColBERT отделяет первое место от второго: "
                        f"{top_colbert:.4f} > {second:.4f}",
                    )
            scores = top["scores"]
            ranks = top["ranks"]
            rerank = scores["rerank"]
            print(
                f"       dense {scores['dense']:.4f} (ранг {ranks['dense']}), "
                f"sparse {scores['sparse']:.4f} (ранг {ranks['sparse']}), "
                f"colbert {scores['colbert']:.4f} (ранг {ranks['colbert']}), "
                f"rerank {'нет' if rerank is None else f'{rerank:.4f}'}"
            )

        # Редкий идентификатор ловится лексикой, а не смыслом: это вклад sparse.
        rare = await service.search("onesmcp_gpu_lock_ttl", limit=3)
        rare_top = rare["results"][0] if rare["results"] else {}
        rare_ranks = rare_top.get("ranks", {})
        check(
            rare_ranks.get("sparse") == 1,
            f"редкий термин: ранг sparse {rare_ranks.get('sparse')}",
        )
        check(
            (rare_top.get("scores", {}).get("sparse") or 0.0) > 0.0,
            f"  лексический вес найден: {rare_top.get('scores', {}).get('sparse')}",
        )

        stats = service.stats()
        check(stats["lessons"] == len(LESSONS), f"в памяти {stats['lessons']} уроков")
        check(
            stats["representations"]["colbert"] == len(LESSONS),
            "ColBERT сохранён у всех уроков",
        )
    finally:
        await service.close()

    if failures:
        print(f"\nне прошло проверок: {len(failures)}")
        return 1
    print("\nвсе проверки прошли")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
