"""Клиент службы расчёта: представления текста и переранжирование.

Служба памяти не считает векторы сама. Она зовёт ``/encode_colbert`` — новый
маршрут, который отдаёт dense, sparse и ColBERT одним проходом. Если звено
старое и такого маршрута не знает, клиент честно откатывается на
``/encode_hybrid`` (dense + sparse), а не подменяет мультивектор чем-то
похожим: режим поиска и причина деградации возвращаются вызывающему.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Self

import httpx

from .config import DEFAULT_USER_AGENT
from .models import VectorSet

_ERROR_BODY_LIMIT = 400
_CONNECT_TIMEOUT = 15.0
_RETRY_AFTER_MAX = 300.0
_BUSY_PAUSE = 0.25
_log = logging.getLogger(__name__)


class EmbeddingsError(RuntimeError):
    """Служба расчёта ответила отказом или недоступна."""


class EmbeddingsUnavailable(EmbeddingsError):
    """До службы расчёта не достучались: сеть, порт, таймаут."""


@dataclass(frozen=True)
class Capabilities:
    dense: bool
    sparse: bool
    colbert: bool
    source: str = ""


class EmbeddingsClient:
    """HTTP-клиент с запоминанием возможностей звена.

    Возможности кэшируются на ``capabilities_ttl`` секунд: после обновления
    службы на tower клиенту не нужно перезапускаться, чтобы увидеть ColBERT.
    """

    def __init__(
        self,
        base_url: str,
        *,
        embeddings_timeout: float = 0.0,
        rerank_timeout: float = 0.0,
        capabilities_ttl: float = 300.0,
        retry_pause: float = 5.0,
        user_agent: str = DEFAULT_USER_AGENT,
        http: httpx.AsyncClient | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.embeddings_timeout = embeddings_timeout
        self.rerank_timeout = rerank_timeout
        self.capabilities_ttl = capabilities_ttl
        self.retry_pause = retry_pause
        self.user_agent = user_agent
        self._http = http
        self._own_http = http is None
        self._colbert_supported: bool | None = None
        self._checked_at = 0.0

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.close()

    async def close(self) -> None:
        if self._own_http and self._http is not None:
            await self._http.aclose()
            self._http = None

    @property
    def http(self) -> httpx.AsyncClient:
        if self._http is None:
            self._http = httpx.AsyncClient()
        return self._http

    async def encode(
        self, texts: list[str], *, max_length: int | None = None
    ) -> tuple[list[VectorSet], str]:
        """Представления для текстов и режим, которым они получены.

        Режим — не украшение: по нему вызывающий видит, был ли ColBERT и
        sparse, и может честно сообщить об этом в ответе поиска.
        """
        if self._colbert_available():
            try:
                payload = await self._post(
                    "/encode_colbert",
                    {"texts": texts, **({"max_length": max_length} if max_length else {})},
                    self.embeddings_timeout,
                )
            except _RouteMissing:
                self._remember_colbert(False)
            else:
                self._remember_colbert(True)
                return self._parse_vectors(payload, texts, expected="full", mode="dense+sparse+colbert")
        try:
            payload = await self._post(
                "/encode_hybrid",
                {"texts": texts, "batch_size": 64},
                self.embeddings_timeout,
            )
        except _RouteMissing:
            payload = await self._post(
                "/encode", {"texts": texts, "batch_size": 64}, self.embeddings_timeout
            )
            return self._parse_vectors(payload, texts, expected="dense", mode="dense")
        return self._parse_vectors(payload, texts, expected="hybrid", mode="dense+sparse")

    async def rerank(
        self, query: str, candidates: list[tuple[str, str]]
    ) -> tuple[list[float] | None, str | None]:
        """Оценки кандидатов или ``(None, причина)``, если переранжирования нет.

        Недоступный реранкер — не повод терять результаты поиска. Но и молчать
        о нём нельзя: причина возвращается рядом с оценками.
        """
        if not candidates:
            return [], None
        try:
            payload = await self._post(
                "/rerank",
                {"query": query, "candidates": candidates},
                self.rerank_timeout,
            )
        except EmbeddingsError as error:
            return None, str(error)
        if not payload.get("available", True):
            return None, "переранжирование недоступно на службе расчёта"
        scores = payload.get("scores")
        if isinstance(scores, dict):
            # Служба расчёта отвечает словарём «id кандидата → оценка».
            # Порядок оценок восстанавливаем по порядку кандидатов.
            ordered: list[float] = []
            missing: list[str] = []
            for identifier, _text in candidates:
                value = scores.get(identifier)
                if value is None:
                    missing.append(identifier)
                else:
                    ordered.append(float(value))
            if missing:
                return None, (
                    "служба расчёта не вернула оценки переранжирования для "
                    f"{len(missing)} кандидатов: {', '.join(missing[:5])}"
                )
            return ordered, None
        if not isinstance(scores, list) or len(scores) != len(candidates):
            return None, (
                "служба расчёта вернула неполные оценки переранжирования: "
                f"{len(scores) if isinstance(scores, list) else 'нет'} на "
                f"{len(candidates)} кандидатов"
            )
        return [float(score) for score in scores], None

    async def stats(self) -> dict | None:
        try:
            response = await self.http.get(
                f"{self.base_url}/stats",
                timeout=5.0,
                headers=self._headers(),
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None

    # ---------- служебное ----------

    def _colbert_available(self) -> bool:
        if self._colbert_supported is None:
            return True
        if time.monotonic() - self._checked_at > self.capabilities_ttl:
            return True
        return self._colbert_supported

    def _remember_colbert(self, supported: bool) -> None:
        self._colbert_supported = supported
        self._checked_at = time.monotonic()

    async def _post(self, path: str, payload: dict, timeout: float) -> dict:
        """Запрос к вычислителю, который не отказывает из-за занятости.

        Видеокарта может быть занята другим расчётом, а служба — ставить запрос
        в очередь или отвечать 503. Ждать дольше — дешевле, чем отказать: агент,
        получив тайм-аут, уйдёт искать обходные пути, и его придётся возвращать
        к задаче. Поэтому ожидание одного ответа по умолчанию без предела
        (``timeout=0``), а занятость и обрывы по времени повторяются, пока
        служба не ответит. Настоящие ошибки — нет соединения, HTTP 4xx/5xx
        кроме 429/503, мусор в ответе — возвращаются сразу.
        """
        pause = max(0.0, self.retry_pause)
        while True:
            response: httpx.Response | None = None
            try:
                response = await self.http.post(
                    f"{self.base_url}{path}",
                    json=payload,
                    timeout=self._timeout(timeout),
                    headers=self._headers(),
                )
            except httpx.ConnectError as error:
                raise EmbeddingsUnavailable(
                    f"служба расчёта недоступна по адресу {self.base_url}: {error}"
                ) from None
            except httpx.ConnectTimeout as error:
                # Соединение не установилось — это не занятость, а недоступность.
                raise EmbeddingsUnavailable(
                    f"служба расчёта не приняла соединение за "
                    f"{_CONNECT_TIMEOUT:.0f} с: {error}"
                ) from None
            except httpx.TimeoutException as error:
                # Не отказ: служба может считать долго. Ждём и переспрашиваем.
                _log.warning(
                    "служба расчёта не ответила за отведённое время (%s): "
                    "ждём %.0f с и повторяем — %s",
                    path,
                    pause,
                    error,
                )
                await self._wait(pause)
                continue
            except httpx.HTTPError as error:
                raise EmbeddingsError(
                    f"служба расчёта: сбой соединения ({path}): {error}"
                ) from None
            if response.status_code in (404, 405):
                raise _RouteMissing(path)
            if response.status_code in (429, 503):
                pause = max(pause, self._retry_after(response), _BUSY_PAUSE)
                _log.warning(
                    "служба расчёта занята (%s, HTTP %s): ждём %.0f с и повторяем",
                    path,
                    response.status_code,
                    pause,
                )
                await self._wait(pause)
                continue
            if response.status_code >= 400:
                raise EmbeddingsError(
                    f"служба расчёта ответила HTTP {response.status_code} "
                    f"({path}): {_error_text(response)}"
                )
            try:
                payload_data = response.json()
            except ValueError:
                raise EmbeddingsError(
                    f"служба расчёта вернула не JSON ({path})"
                ) from None
            if not isinstance(payload_data, dict):
                raise EmbeddingsError(f"служба расчёта вернула не объект ({path})")
            return payload_data

    def _headers(self) -> dict[str, str]:
        """User-Agent: телеметрия расчётчика отличает приложение от прогонов."""
        user_agent = (self.user_agent or "").strip()
        return {"User-Agent": user_agent} if user_agent else {}

    def _timeout(self, read_timeout: float) -> httpx.Timeout:
        """Соединение — коротко, ответ — сколько нужно (0 — без предела)."""
        return httpx.Timeout(
            connect=_CONNECT_TIMEOUT,
            read=None if read_timeout <= 0 else read_timeout,
            write=None,
            pool=None,
        )

    @staticmethod
    def _retry_after(response: httpx.Response) -> float:
        raw = response.headers.get("Retry-After")
        if not raw:
            return 0.0
        try:
            return min(max(float(raw), 0.0), _RETRY_AFTER_MAX)
        except ValueError:
            return 0.0

    @staticmethod
    async def _wait(pause: float) -> None:
        if pause > 0.0:
            await asyncio.sleep(pause)

    def _parse_vectors(
        self, payload: dict, texts: list[str], *, expected: str, mode: str
    ) -> tuple[list[VectorSet], str]:
        raw = payload.get("vectors")
        if not isinstance(raw, list) or len(raw) != len(texts):
            raise EmbeddingsError(
                "служба расчёта вернула не тот набор векторов: "
                f"{len(raw) if isinstance(raw, list) else 'нет'} на "
                f"{len(texts)} текстов"
            )
        vectors: list[VectorSet] = []
        for item in raw:
            if not isinstance(item, dict):
                raise EmbeddingsError("служба расчёта вернула вектор не объектом")
            dense = item.get("dense")
            if not isinstance(dense, list) or not dense:
                raise EmbeddingsError("служба расчёта вернула пустой dense-вектор")
            indices = item.get("sparse_indices") or []
            values = item.get("sparse_values") or []
            if len(indices) != len(values):
                raise EmbeddingsError(
                    "служба расчёта вернула sparse разной длины: "
                    f"{len(indices)} индексов и {len(values)} значений"
                )
            colbert = item.get("colbert")
            if expected == "full" and (not isinstance(colbert, list) or not colbert):
                raise EmbeddingsError(
                    "служба расчёта ответила на /encode_colbert без ColBERT"
                )
            vectors.append(
                VectorSet(
                    dense=[float(value) for value in dense],
                    sparse_indices=[int(value) for value in indices],
                    sparse_values=[float(value) for value in values],
                    colbert=(
                        [[float(value) for value in token] for token in colbert]
                        if isinstance(colbert, list) and colbert
                        else None
                    ),
                )
            )
        return vectors, mode


class _RouteMissing(EmbeddingsError):
    """Маршрута нет: звено старше, чем клиент. Это повод откатиться."""


def _error_text(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:_ERROR_BODY_LIMIT] or "пустой ответ"
    if isinstance(payload, dict):
        for key in ("error", "message", "detail"):
            value = payload.get(key)
            if isinstance(value, str):
                return value[:_ERROR_BODY_LIMIT]
    return str(payload)[:_ERROR_BODY_LIMIT]
