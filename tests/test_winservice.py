"""Служба Windows: конфигурация, окружение ребёнка и журнал."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

from onesmcp_memory import winservice


@pytest.fixture
def paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(winservice, "CONFIG_PATH", tmp_path / "service.json")
    monkeypatch.setattr(winservice, "LOG_PATH", tmp_path / "memory.log")
    return tmp_path


def test_config_roundtrip(paths: Path):
    config = {
        "db_path": str(paths / "memory.db"),
        "embeddings_url": "http://127.0.0.1:60175",
        "host": "127.0.0.1",
        "port": 49510,
        "colbert_max_tokens": 512,
    }

    winservice.save_config(config)

    assert winservice.load_config() == config
    assert winservice.CONFIG_PATH.read_text(encoding="utf-8").endswith("\n")


def test_child_environment_has_only_memory_settings(paths: Path):
    config = {
        "db_path": str(paths / "memory.db"),
        "embeddings_url": "http://127.0.0.1:60174/",
        "host": "0.0.0.0",
        "port": 50000,
        "colbert_max_tokens": 128,
    }

    env = winservice.child_environment(config)

    assert env["ONESMCP_MEMORY_DB_PATH"] == config["db_path"]
    assert env["ONESMCP_MEMORY_EMBEDDINGS_URL"] == "http://127.0.0.1:60174/"
    assert env["ONESMCP_MEMORY_HOST"] == "0.0.0.0"
    assert env["ONESMCP_MEMORY_PORT"] == "50000"
    assert env["ONESMCP_MEMORY_COLBERT_MAX_TOKENS"] == "128"
    assert env["PYTHONIOENCODING"] == "utf-8"


def test_child_environment_defaults(paths: Path):
    env = winservice.child_environment({"db_path": "base.db"})

    assert env["ONESMCP_MEMORY_EMBEDDINGS_URL"] == "http://127.0.0.1:60174"
    assert env["ONESMCP_MEMORY_PORT"] == "49510"
    assert env["ONESMCP_MEMORY_COLBERT_MAX_TOKENS"] == "256"


def test_build_command_runs_cli():
    command = winservice.build_command({})

    assert command[1:] == ["-m", "onesmcp_memory.cli"]
    assert Path(command[0]).name.lower().startswith("python")


def test_default_db_is_under_programdata():
    db = winservice.default_service_db()

    assert db.name == "memory.db"
    assert "onesmcp-memory" in str(db)
    assert "AppData" not in str(db)


def test_service_environment_contains_project_and_python():
    env = winservice.service_environment()

    joined = "\n".join(env)
    assert "PYTHONPATH=" in joined
    assert str(Path(winservice.__file__).resolve().parents[1]) in joined
    assert "PYTHONIOENCODING=utf-8" in env


def test_open_log_rotates_big_file(paths: Path):
    winservice.LOG_PATH.write_bytes(b"x" * (winservice.LOG_LIMIT + 1))

    with winservice.open_log() as log:
        log.write(b"new line\n")

    rotated = winservice.LOG_PATH.with_suffix(".log.1")
    assert rotated.exists()
    assert winservice.LOG_PATH.read_bytes() == b"new line\n"


def test_ensure_python_service_copies_executable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    prefix = tmp_path / "venv"
    site = tmp_path / "site"
    (site / "win32").mkdir(parents=True)
    (site / "win32" / "pythonservice.exe").write_bytes(b"exe")
    monkeypatch.setattr(winservice.sys, "prefix", str(prefix))
    monkeypatch.setattr(
        winservice.sysconfig,
        "get_paths",
        lambda: {"purelib": str(site)},
    )

    target = winservice.ensure_python_service()

    assert target == prefix / "pythonservice.exe"
    assert target.read_bytes() == b"exe"
    # Повторный вызов ничего не ломает.
    assert winservice.ensure_python_service() == target


@pytest.mark.skipif(sys.platform != "win32", reason="служба только для Windows")
def test_service_class_is_declared():
    assert winservice.MemoryService._svc_name_ == "onesmcp-memory"
    assert "MCP" in winservice.MemoryService._svc_description_


@pytest.mark.skipif(sys.platform != "win32", reason="служба только для Windows")
def test_service_installed_false_when_query_fails(monkeypatch: pytest.MonkeyPatch):
    def missing(*_args, **_kwargs):
        raise winservice.win32api.error(1060, "OpenService", "нет такой службы")

    monkeypatch.setattr(winservice.win32serviceutil, "QueryServiceStatus", missing)

    assert winservice.service_installed() is False


@pytest.mark.skipif(sys.platform != "win32", reason="служба только для Windows")
def test_install_over_existing_service_updates_config(
    paths: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(winservice, "ensure_python_service", lambda: None)
    monkeypatch.setattr(winservice, "configure_service_environment", lambda: None)
    monkeypatch.setattr(winservice, "service_installed", lambda: True)
    monkeypatch.setattr(winservice, "restart_service", lambda: "перезапущена")

    def forbidden(*_args, **_kwargs):
        raise AssertionError("InstallService не должен вызываться для установленной службы")

    monkeypatch.setattr(winservice.win32serviceutil, "InstallService", forbidden)

    winservice.main(["install", "--embeddings-url", "http://127.0.0.1:60174/"])

    config = winservice.load_config()
    assert config["embeddings_url"] == "http://127.0.0.1:60174"
    out = capsys.readouterr().out
    assert "уже установлена" in out
    assert "перезапущена" in out


@pytest.mark.skipif(sys.platform != "win32", reason="служба только для Windows")
def test_remove_missing_service_is_not_an_error(
    paths: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    monkeypatch.setattr(winservice, "service_installed", lambda: False)

    def forbidden(*_args, **_kwargs):
        raise AssertionError("RemoveService не должен вызываться без службы")

    monkeypatch.setattr(winservice.win32serviceutil, "RemoveService", forbidden)

    winservice.main(["remove"])

    assert "не установлена" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform != "win32", reason="служба только для Windows")
def test_restart_service_starts_stopped(monkeypatch: pytest.MonkeyPatch):
    calls: list[str] = []
    monkeypatch.setattr(
        winservice.win32serviceutil,
        "QueryServiceStatus",
        lambda _name: (0, winservice.win32service.SERVICE_STOPPED),
    )
    monkeypatch.setattr(
        winservice.win32serviceutil, "StartService", lambda name: calls.append(f"start:{name}")
    )
    monkeypatch.setattr(
        winservice.win32serviceutil,
        "RestartService",
        lambda name: calls.append(f"restart:{name}"),
    )

    assert winservice.restart_service() == "запущена"
    assert calls == ["start:onesmcp-memory"]
