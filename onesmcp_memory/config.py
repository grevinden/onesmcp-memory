"""Настройки службы памяти. Префикс окружения — ``ONESMCP_MEMORY_``.

Ничего секретного здесь нет: адрес вычислителя, путь к базе и пределы
поиска. Значения читаются один раз при старте; менять их на ходу не нужно.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

from . import __version__

DEFAULT_PORT = 49510
DEFAULT_EMBEDDINGS_URL = "http://127.0.0.1:60174"

# Как служба представляется расчётчику в User-Agent: телеметрия показывает
# «IP · приложение». Боевой режим называет приложение, проверки — тестовый агент,
# чтобы в телеметрии не путать живой трафик с прогонами.
DEFAULT_USER_AGENT = "onesmcp-memory"
TEST_USER_AGENT = "onesmcp-memory-test"


def default_data_dir() -> Path:
    """Каталог состояния: рядом с профилем пользователя, не в репозитории."""
    if os.name == "nt":
        base = os.environ.get("APPDATA") or str(Path.home())
    else:
        base = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(base) / "onesmcp-memory"


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return int(raw)
    except ValueError:
        raise SystemExit(f"{name}: ожидается целое число, получено {raw!r}") from None


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw in (None, ""):
        return default
    try:
        return float(raw)
    except ValueError:
        raise SystemExit(f"{name}: ожидается число, получено {raw!r}") from None


@dataclass(frozen=True)
class Settings:
    db_path: Path
    embeddings_url: str = DEFAULT_EMBEDDINGS_URL
    host: str = "127.0.0.1"
    port: int = DEFAULT_PORT
    # Предел ожидания одного ответа; 0 — ждать сколько потребуется. Тайм-аут
    # не отказ: клиент переспрашивает, пока служба занята или считает.
    embeddings_timeout: float = 0.0
    rerank_timeout: float = 0.0
    colbert_max_tokens: int = 256
    candidate_limit: int = 200
    colbert_limit: int = 100
    rerank_limit: int = 30
    min_rerank: float = 0.02
    rrf_k: int = 60
    capabilities_ttl: float = 300.0
    user_agent: str = f"{DEFAULT_USER_AGENT}/{__version__}"

    @classmethod
    def from_env(cls) -> Settings:
        db_path = Path(
            _env(
                "ONESMCP_MEMORY_DB_PATH",
                str(default_data_dir() / "memory.db"),
            )
        )
        return cls(
            db_path=db_path,
            embeddings_url=_env(
                "ONESMCP_MEMORY_EMBEDDINGS_URL", DEFAULT_EMBEDDINGS_URL
            ).rstrip("/"),
            host=_env("ONESMCP_MEMORY_HOST", "127.0.0.1"),
            port=_env_int("ONESMCP_MEMORY_PORT", DEFAULT_PORT),
            embeddings_timeout=_env_float("ONESMCP_MEMORY_EMBEDDINGS_TIMEOUT", 0.0),
            rerank_timeout=_env_float("ONESMCP_MEMORY_RERANK_TIMEOUT", 0.0),
            colbert_max_tokens=_env_int("ONESMCP_MEMORY_COLBERT_MAX_TOKENS", 256),
            candidate_limit=_env_int("ONESMCP_MEMORY_CANDIDATE_LIMIT", 200),
            colbert_limit=_env_int("ONESMCP_MEMORY_COLBERT_LIMIT", 100),
            rerank_limit=_env_int("ONESMCP_MEMORY_RERANK_LIMIT", 30),
            min_rerank=_env_float("ONESMCP_MEMORY_MIN_RERANK", 0.02),
            rrf_k=_env_int("ONESMCP_MEMORY_RRF_K", 60),
            capabilities_ttl=_env_float("ONESMCP_MEMORY_CAPABILITIES_TTL", 300.0),
            user_agent=_env(
                "ONESMCP_MEMORY_USER_AGENT",
                f"{DEFAULT_USER_AGENT}/{__version__}",
            ),
        )

    def validate(self) -> None:
        if not 1 <= self.colbert_max_tokens <= 4096:
            raise SystemExit("ONESMCP_MEMORY_COLBERT_MAX_TOKENS: допустимо 1…4096")
        for name, value, maximum in (
            ("CANDIDATE_LIMIT", self.candidate_limit, 100_000),
            ("COLBERT_LIMIT", self.colbert_limit, 100_000),
            ("RERANK_LIMIT", self.rerank_limit, 10_000),
            ("RRF_K", self.rrf_k, 10_000),
        ):
            if not 1 <= value <= maximum:
                raise SystemExit(
                    f"ONESMCP_MEMORY_{name}: допустимо 1…{maximum}, получено {value}"
                )
        if self.colbert_limit > self.candidate_limit:
            raise SystemExit(
                "ONESMCP_MEMORY_COLBERT_LIMIT не может быть больше "
                "ONESMCP_MEMORY_CANDIDATE_LIMIT"
            )
        if self.rerank_limit > self.candidate_limit:
            raise SystemExit(
                "ONESMCP_MEMORY_RERANK_LIMIT не может быть больше "
                "ONESMCP_MEMORY_CANDIDATE_LIMIT"
            )
        for name, value in (
            ("EMBEDDINGS_TIMEOUT", self.embeddings_timeout),
            ("RERANK_TIMEOUT", self.rerank_timeout),
        ):
            if value < 0:
                raise SystemExit(
                    f"ONESMCP_MEMORY_{name}: допустимо 0 или больше, 0 — ждать "
                    f"ответа без предела, получено {value}"
                )
        if not 0.0 <= self.min_rerank <= 1.0:
            raise SystemExit(
                "ONESMCP_MEMORY_MIN_RERANK: допустимо 0…1, "
                f"получено {self.min_rerank}"
            )
        if not self.user_agent.strip() or len(self.user_agent) > 200:
            raise SystemExit(
                "ONESMCP_MEMORY_USER_AGENT: нужна непустая строка до 200 символов"
            )
        if not 1 <= self.port <= 65535:
            raise SystemExit(f"ONESMCP_MEMORY_PORT: недопустимый порт {self.port}")


def print_settings(settings: Settings) -> None:
    """Строка запуска без секретов: только то, что помогает диагностике."""
    print(
        f"onesmcp-memory: {settings.host}:{settings.port}, "
        f"база {settings.db_path}, вычислитель {settings.embeddings_url}",
        file=sys.stderr,
    )
