"""Живые проверки на боевом расчётчике: настоящие эмбеддинги и реранкер.

Подставные векторы дают логику, но не качество и не скорость. Поэтому эти
тесты не пропускаются при недоступном расчётчике: они падают и просят
восстановить расчёт — «пропущено» не значит «проверено». Время каждого шага
печатается: скорость видна только здесь, на боевой модели.
"""
from __future__ import annotations

import os
import time

import httpx
import pytest

from onesmcp_memory.config import TEST_USER_AGENT, Settings
from onesmcp_memory.service import MemoryService
from onesmcp_memory.vectors import EmbeddingsClient

pytestmark = pytest.mark.live

LIVE_URL = os.environ.get("ONESMCP_MEMORY_LIVE_URL", "http://nas.local:60174")


async def _compute() -> dict:
    """Проверить, что боевой расчётчик на месте и работает на CUDA."""
    try:
        async with httpx.AsyncClient() as http:
            response = await http.get(f"{LIVE_URL}/stats", timeout=20)
            response.raise_for_status()
            stats = response.json()
    except (httpx.HTTPError, ValueError) as error:
        pytest.fail(
            f"боевой расчётчик {LIVE_URL} недоступен: {error}. Проверка "
            "остановлена: тестировать на процессоре или подставных векторах "
            "нельзя. Восстановите расчётчик и запустите тесты снова."
        )
    if stats.get("device") != "cuda":
        pytest.fail(
            f"расчётчик {LIVE_URL} работает на {stats.get('device')!r}, а не на "
            "CUDA: это не боевой режим. Проверка остановлена."
        )
    if not stats.get("model_loaded") or not stats.get("reranker_loaded"):
        pytest.fail(
            f"расчётчик {LIVE_URL} не загрузил модель или реранкер: {stats}. "
            "Проверка остановлена."
        )
    return stats


def _service(tmp_path) -> MemoryService:
    return MemoryService(
        Settings(
            db_path=tmp_path / "live.db",
            embeddings_url=LIVE_URL,
            capabilities_ttl=1.0,
            user_agent=TEST_USER_AGENT,
        )
    )


async def test_live_compute_ready():
    stats = await _compute()

    print(
        f"\ncompute {LIVE_URL}: версия {stats['version']}, "
        f"device={stats['device']}, модель {stats['model_name']}"
    )


async def test_live_encode_and_rerank_timings():
    await _compute()
    client = EmbeddingsClient(
        LIVE_URL, capabilities_ttl=1.0, user_agent=TEST_USER_AGENT
    )
    texts = [
        "Пароль можно передать из файла: --request-database-password < sqlpwd.txt.",
        "Документ не проводится: перед проведением проверить заполнение склада.",
    ]
    try:
        started = time.perf_counter()
        vectors, mode = await client.encode(texts, max_length=256)
        encode_seconds = time.perf_counter() - started
        started = time.perf_counter()
        scores, reason = await client.rerank(
            "sqlpwd", [("1", texts[0]), ("2", texts[1])]
        )
        rerank_seconds = time.perf_counter() - started
    finally:
        await client.close()

    print(
        f"\nencode {encode_seconds:.2f} с на {len(texts)} текста, "
        f"rerank {rerank_seconds:.2f} с на 2 кандидата; режим {mode}"
    )
    assert mode == "dense+sparse+colbert"
    assert vectors[0].sparse_indices
    assert vectors[0].colbert
    assert scores is not None and reason is None
    assert scores[0] > scores[1]


async def test_live_search_returns_versions_in_rerank_order(tmp_path):
    service = _service(tmp_path)
    try:
        await _compute()
        started = time.perf_counter()
        created = await service.add_lesson(
            title="1С: запуск автономного сервера ibsrv",
            lesson="Пароль можно передать из файла: --request-database-password "
            "< sqlpwd.txt.",
            tags=["1С", "ibsrv"],
        )
        add_seconds = time.perf_counter() - started
        await service.update_lesson(
            created["id"],
            lesson="Пароль передаётся ключом --request-database-password "
            "из sqlpwd.txt.",
            tags=["1С", "ibsrv", "пароль"],
        )
        await service.add_lesson(
            title="1С: строка соединения с информационной базой",
            lesson="Пароль в строке соединения: File=...;Usr=...;Pwd=...",
            tags=["1С"],
        )

        started = time.perf_counter()
        payload = await service.search("sqlpwd", compact=True)
        search_seconds = time.perf_counter() - started
        started = time.perf_counter()
        filtered = await service.search(
            "sqlpwd", compact=True, max_ranks={"rerank": 1}
        )
        filtered_seconds = time.perf_counter() - started

        old = None
        group = next(
            item
            for item in payload["results"]
            if item["lesson_id"] == created["id"]
        )
        versions = group["versions"]
        if versions[0]["revision"] is not None:
            old = service.get_lesson(created["id"], revision=versions[0]["revision"])
    finally:
        await service.close()

    print(
        f"\nadd {add_seconds:.2f} с, поиск {search_seconds:.2f} с, "
        f"поиск с фильтром {filtered_seconds:.2f} с; режим {payload['mode']}"
    )
    for version in versions:
        print(
            f"  revision={version['revision']} "
            f"rerank={version['scores']['rerank']} "
            f"rank={version['ranks']['rerank']} title={version['title']!r}"
        )

    assert payload["mode"] == "dense+sparse+colbert+rerank"
    assert payload["degraded"] == []
    assert set(group) == {"lesson_id", "versions"}
    assert len(versions) == 2
    assert [item["ranks"]["rerank"] for item in versions] == [1, 2]
    assert versions[0]["scores"]["rerank"] >= versions[1]["scores"]["rerank"]
    assert all(
        "lesson" not in item and "current" not in item for item in versions
    )
    assert all("rrf" in item["scores"] for item in versions)
    assert old is not None and old["title"] == versions[0]["title"]

    kept = next(
        item for item in filtered["results"] if item["lesson_id"] == created["id"]
    )["versions"]
    print(f"  фильтр max_ranks rerank=1 оставил {len(kept)} версию")
    assert len(kept) == 1
    assert kept[0]["ranks"]["rerank"] == 1


async def test_live_threshold_gives_honest_empty(tmp_path):
    service = _service(tmp_path)
    try:
        await _compute()
        await service.add_lesson(
            title="Документ не проводится",
            lesson="Перед проведением проверить заполнение склада.",
            tags=["1С"],
        )
        started = time.perf_counter()
        payload = await service.search("как приготовить борщ", compact=True)
        search_seconds = time.perf_counter() - started
    finally:
        await service.close()

    print(
        f"\nнерелевантный запрос {search_seconds:.2f} с, "
        f"below_threshold={payload['below_threshold']}"
    )
    assert payload["results"] == []
    assert "порог" in payload["hint"].casefold()


async def test_live_rerank_scores_do_not_depend_on_batch(tmp_path):
    """Скор пары не зависит от соседей и порядка: min_scores сравнимы."""
    await _compute()
    client = EmbeddingsClient(
        LIVE_URL, capabilities_ttl=1.0, user_agent=TEST_USER_AGENT
    )
    query = "запуск автономного сервера 1С ibsrv пароль"
    base = [
        "Урок: запуск автономного сервера ibsrv, пароль из файла.",
        "Урок: настройка расписания обмена между узлами.",
        "Урок: регистрация базы в кластере серверов 1С.",
    ]
    extra = [
        f"Урок номер {index}: заметка про обслуживание сервера и резервные копии."
        for index in range(40)
    ]
    try:
        small = [(f"b{index}", text) for index, text in enumerate(base)]
        big = small + [(f"e{index}", text) for index, text in enumerate(extra)]
        reversed_big = list(reversed(big))
        first, _ = await client.rerank(query, small)
        second, _ = await client.rerank(query, big)
        third, _ = await client.rerank(query, reversed_big)
    finally:
        await client.close()

    assert first is not None and second is not None and third is not None
    print(
        f"\nrerank: 3 пары {first[0]:.6f}, 43 пары {second[0]:.6f}, "
        f"обратный порядок {third[-1]:.6f}"
    )
    # Скор пары попарный: соседи и порядок дают только шум вычислений
    # (около 3e-4 на fp16), а не сдвиг шкалы. Значит min_scores сравнимы
    # между запросами, но побитового равенства нет.
    assert abs(second[0] - first[0]) < 0.002
    assert abs(third[-1] - second[0]) < 0.002
