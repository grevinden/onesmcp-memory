"""Клиент службы расчёта: маршруты, откат на старое звено и переранжирование."""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from onesmcp_memory.config import TEST_USER_AGENT, Settings
from onesmcp_memory.vectors import (
    EmbeddingsClient,
    EmbeddingsError,
    EmbeddingsUnavailable,
)


def _vector(dense: list[float], sparse: bool = True, colbert: bool = True) -> dict:
    payload: dict = {"dense": dense, "sparse_indices": [], "sparse_values": []}
    if sparse:
        payload["sparse_indices"] = [1, 2]
        payload["sparse_values"] = [0.5, 0.25]
    if colbert:
        payload["colbert"] = [[1.0, 0.0], [0.0, 1.0]]
    return payload


def _client(handler, **kwargs) -> EmbeddingsClient:
    transport = httpx.MockTransport(handler)
    return EmbeddingsClient(
        "http://compute:60174",
        http=httpx.AsyncClient(transport=transport),
        **kwargs,
    )


async def test_encode_colbert_full():
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/encode_colbert"
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"vectors": [_vector([1.0, 0.0])]})

    client = _client(handler)
    try:
        vectors, mode = await client.encode(["текст"], max_length=32)
    finally:
        await client.close()

    assert mode == "dense+sparse+colbert"
    assert vectors[0].representations == ("dense", "sparse", "colbert")
    assert seen == [{"texts": ["текст"], "max_length": 32}]


async def test_encode_falls_back_to_hybrid_when_route_missing():
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/encode_colbert":
            return httpx.Response(404, json={"error": "нет маршрута"})
        return httpx.Response(200, json={"vectors": [_vector([1.0, 0.0], colbert=False)]})

    client = _client(handler)
    try:
        vectors, mode = await client.encode(["текст"])
    finally:
        await client.close()

    assert paths == ["/encode_colbert", "/encode_hybrid"]
    assert mode == "dense+sparse"
    assert vectors[0].colbert is None


async def test_encode_falls_back_to_dense_only():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/encode":
            return httpx.Response(200, json={"vectors": [{"dense": [0.0, 1.0]}]})
        return httpx.Response(404, json={})

    client = _client(handler)
    try:
        vectors, mode = await client.encode(["текст"])
    finally:
        await client.close()

    assert mode == "dense"
    assert vectors[0].sparse_indices == []
    assert vectors[0].representations == ("dense",)


async def test_missing_colbert_in_full_answer_is_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"vectors": [_vector([1.0], colbert=False)]})

    client = _client(handler)
    try:
        with pytest.raises(EmbeddingsError, match="без ColBERT"):
            await client.encode(["текст"])
    finally:
        await client.close()


async def test_mismatched_vector_count_is_an_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"vectors": []})

    client = _client(handler)
    try:
        with pytest.raises(EmbeddingsError, match="не тот набор векторов"):
            await client.encode(["первый", "второй"])
    finally:
        await client.close()


async def test_capabilities_are_cached_after_404():
    paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        paths.append(request.url.path)
        if request.url.path == "/encode_colbert":
            return httpx.Response(404, json={})
        return httpx.Response(200, json={"vectors": [_vector([1.0], colbert=False)]})

    client = _client(handler)
    try:
        await client.encode(["первый"])
        await client.encode(["второй"])
    finally:
        await client.close()

    # Второй раз пробовать ColBERT смысла нет: звено уже опознано как старое.
    assert paths == ["/encode_colbert", "/encode_hybrid", "/encode_hybrid"]


async def test_connect_error_is_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("нет соединения", request=request)

    client = _client(handler)
    try:
        with pytest.raises(EmbeddingsUnavailable, match="недоступна"):
            await client.encode(["текст"])
    finally:
        await client.close()


async def test_timeout_is_retried_not_refused():
    attempts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.path)
        if len(attempts) == 1:
            raise httpx.ReadTimeout("долго", request=request)
        return httpx.Response(200, json={"vectors": [_vector([1.0, 0.0])]})

    client = _client(handler, embeddings_timeout=7, retry_pause=0)
    try:
        vectors, mode = await client.encode(["текст"])
    finally:
        await client.close()

    # Тайм-аут — не отказ: запрос повторён, ответ получен.
    assert len(attempts) == 2
    assert mode == "dense+sparse+colbert"
    assert vectors[0].representations == ("dense", "sparse", "colbert")


async def test_busy_service_is_awaited():
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        if len(attempts) == 1:
            return httpx.Response(503, headers={"Retry-After": "0"}, json={})
        return httpx.Response(200, json={"scores": [0.9, 0.1]})

    client = _client(handler, retry_pause=0)
    try:
        scores, reason = await client.rerank("запрос", [("1", "а"), ("2", "б")])
    finally:
        await client.close()

    # Занятая видеокарта — повод подождать, а не отказать.
    assert len(attempts) == 2
    assert scores == [0.9, 0.1]
    assert reason is None


async def test_server_error_is_explained():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "модель не загрузилась"})

    client = _client(handler)
    try:
        with pytest.raises(EmbeddingsError, match="HTTP 500.*модель не загрузилась"):
            await client.encode(["текст"])
    finally:
        await client.close()


async def test_rerank_scores_roundtrip():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/rerank"
        return httpx.Response(200, json={"scores": [0.9, 0.1]})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "текст"), ("2", "другой")])
    finally:
        await client.close()

    assert scores == [0.9, 0.1]
    assert reason is None


async def test_rerank_accepts_id_keyed_scores():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"available": True, "scores": {"2": 0.2, "1": 0.7}})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "а"), ("2", "б")])
    finally:
        await client.close()

    assert reason is None
    assert scores == [0.7, 0.2]


async def test_rerank_id_keyed_scores_missing_candidate():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"available": True, "scores": {"1": 0.7}})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "а"), ("2", "б")])
    finally:
        await client.close()

    assert scores is None
    assert reason is not None
    assert "2" in reason


async def test_rerank_empty_candidates_does_not_call_service():
    def handler(request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("вызова быть не должно")

    client = _client(handler)
    try:
        assert await client.rerank("запрос", []) == ([], None)
    finally:
        await client.close()


async def test_rerank_failure_is_reported_not_raised():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "модель не загрузилась"})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "текст")])
    finally:
        await client.close()

    assert scores is None
    assert reason is not None
    assert "HTTP 500" in reason
    assert "модель не загрузилась" in reason


async def test_rerank_partial_scores_are_refused():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"scores": [0.5]})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "а"), ("2", "б")])
    finally:
        await client.close()

    assert scores is None
    assert reason is not None
    assert "неполные" in reason


async def test_rerank_explicitly_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"available": False, "scores": []})

    client = _client(handler)
    try:
        scores, reason = await client.rerank("запрос", [("1", "а")])
    finally:
        await client.close()

    assert scores is None
    assert reason == "переранжирование недоступно на службе расчёта"


async def test_stats_none_when_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("нет соединения", request=request)

    client = _client(handler)
    try:
        assert await client.stats() is None
    finally:
        await client.close()


async def test_user_agent_identifies_application_and_test_runs():
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.headers["user-agent"])
        return httpx.Response(200, json={"scores": [0.9]})

    client = _client(handler)
    try:
        await client.rerank("запрос", [("1", "а")])
    finally:
        await client.close()

    # Боевой режим называет приложение: телеметрия расчётчика это показывает.
    assert seen == ["onesmcp-memory"]

    client = _client(handler, user_agent=TEST_USER_AGENT)
    try:
        await client.rerank("запрос", [("1", "а")])
    finally:
        await client.close()

    # Прогон обязан представляться тестовым агентом, а не боевым.
    assert seen[-1] == "onesmcp-memory-test"


def test_settings_name_application_and_allow_test_agent(monkeypatch):
    settings = Settings(db_path=Path(":memory:"))
    # По умолчанию — приложение с версией, а не безымянный httpx.
    assert settings.user_agent.startswith("onesmcp-memory/")
    assert settings.user_agent != TEST_USER_AGENT

    monkeypatch.setenv("ONESMCP_MEMORY_USER_AGENT", TEST_USER_AGENT)
    assert Settings.from_env().user_agent == TEST_USER_AGENT


async def test_connect_timeout_is_unavailable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectTimeout("нет соединения", request=request)

    client = _client(handler, embeddings_timeout=7, retry_pause=0)
    try:
        with pytest.raises(EmbeddingsUnavailable, match="не приняла соединение"):
            await client.encode(["текст"])
    finally:
        await client.close()
