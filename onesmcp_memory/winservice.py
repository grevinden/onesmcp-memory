"""Windows-служба onesmcp-memory: постоянный запуск MCP-сервера памяти.

Сам MCP-сервер в процессе службы не живёт: uvicorn запускается внутри
``MCPServer.run()`` и не отдаёт объект для аккуратной остановки. Поэтому служба
запускает дочерний процесс, пишет его вывод в файл и перезапускает при аварии.
Настройки (без секретов) лежат в ``%PROGRAMDATA%\\onesmcp-memory\\service.json``.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import sysconfig
import threading
from pathlib import Path
from typing import Any

SERVICE_NAME = "onesmcp-memory"
SERVICE_DISPLAY = "one-s-mcp Memory"
SERVICE_DESCRIPTION = (
    "Память уроков агента one-s-mcp: MCP-служба с гибридным поиском "
    "dense + sparse + ColBERT и переранжированием"
)
PROGRAM_DATA = Path(os.environ.get("PROGRAMDATA", r"C:\ProgramData"))
CONFIG_PATH = PROGRAM_DATA / "onesmcp-memory" / "service.json"
LOG_PATH = CONFIG_PATH.parent / "memory.log"
LOG_LIMIT = 5 * 1024 * 1024
SERVICE_KEY = rf"SYSTEM\CurrentControlSet\Services\{SERVICE_NAME}"

if sys.platform == "win32":
    import win32api
    import win32con
    import win32service
    import win32serviceutil

DEFAULT_PORT = 49510
DEFAULT_EMBEDDINGS_URL = "http://127.0.0.1:60174"
DEFAULT_COLBERT_TOKENS = 256


def default_service_db() -> Path:
    """База службы — в ProgramData, а не в профиле пользователя.

    Служба работает под LocalSystem, у которого свой ``%APPDATA%``; данные,
    записанные туда, трудно найти и легко потерять при смене учётной записи.
    """
    return PROGRAM_DATA / "onesmcp-memory" / "memory.db"


def save_config(config: dict[str, Any]) -> None:
    CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONFIG_PATH.write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_config() -> dict[str, Any]:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def memory_python() -> str:
    """Интерпретатор для дочернего процесса, а не сам ``pythonservice.exe``."""
    candidates = [
        Path(sys.prefix) / "Scripts" / "python.exe",
        Path(sys.prefix) / "python.exe",
        Path(sys.base_prefix) / "python.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def build_command(_config: dict[str, Any] | None = None) -> list[str]:
    """Команда дочернего процесса: настройки передаются окружением."""
    return [memory_python(), "-m", "onesmcp_memory.cli"]


def child_environment(config: dict[str, Any]) -> dict[str, str]:
    """Окружение ребёнка: окружение службы плюс настройки памяти.

    Копия окружения нужна ради PATH и системных переменных; настройки памяти
    перекрывают одноимённые переменные, если они случайно были в окружении.
    """
    env = os.environ.copy()
    env.update(
        {
            "PYTHONIOENCODING": "utf-8",
            "ONESMCP_MEMORY_DB_PATH": str(config["db_path"]),
            "ONESMCP_MEMORY_EMBEDDINGS_URL": str(
                config.get("embeddings_url", DEFAULT_EMBEDDINGS_URL)
            ),
            "ONESMCP_MEMORY_HOST": str(config.get("host", "127.0.0.1")),
            "ONESMCP_MEMORY_PORT": str(config.get("port", DEFAULT_PORT)),
            "ONESMCP_MEMORY_COLBERT_MAX_TOKENS": str(
                config.get("colbert_max_tokens", DEFAULT_COLBERT_TOKENS)
            ),
        }
    )
    return env


def service_environment() -> list[str]:
    """PYTHONPATH/PATH для ``pythonservice.exe``: он не читает ``.pth``.

    Без этого служба падает с 1053: ``ModuleNotFoundError: No module named
    'servicemanager'`` или ``No module named 'onesmcp_memory'``.
    """
    site_packages = Path(sysconfig.get_paths()["purelib"])
    python_paths: list[Path] = [Path(__file__).resolve().parents[1]]
    for relative in ("", "win32", "win32/lib", "pythonwin"):
        candidate = site_packages / relative
        if candidate.is_dir():
            python_paths.append(candidate)
    seen: list[str] = []
    for path in python_paths:
        text = str(path)
        if text not in seen:
            seen.append(text)

    windir = os.environ.get("WINDIR", r"C:\Windows")
    search_paths = [
        str(Path(sys.executable).parent),
        str(Path(sys.prefix)),
        str(Path(sys.base_prefix)),
        str(Path(windir) / "system32"),
        windir,
    ]
    seen_paths: list[str] = []
    for path in search_paths:
        if path and path not in seen_paths:
            seen_paths.append(path)

    return [
        "PATH=" + ";".join(seen_paths),
        "PYTHONPATH=" + ";".join(seen),
        "PYTHONIOENCODING=utf-8",
    ]


def configure_service_environment() -> None:
    """Записать PYTHONPATH/PATH в реестр службы (только на Windows)."""
    if sys.platform != "win32":  # pragma: no cover
        return
    key = win32api.RegCreateKey(win32con.HKEY_LOCAL_MACHINE, SERVICE_KEY)
    try:
        win32api.RegSetValueEx(
            key,
            "Environment",
            0,
            win32con.REG_MULTI_SZ,
            service_environment(),
        )
    finally:
        win32api.RegCloseKey(key)


def open_log():
    """Открыть журнал на дозапись, отодвинув слишком большой файл в ``.1``."""
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    if LOG_PATH.exists() and LOG_PATH.stat().st_size > LOG_LIMIT:
        rotated = LOG_PATH.with_suffix(".log.1")
        if rotated.exists():
            rotated.unlink()
        LOG_PATH.rename(rotated)
    return open(LOG_PATH, "ab", buffering=0)


if sys.platform == "win32":

    class MemoryService(win32serviceutil.ServiceFramework):  # type: ignore[misc]
        _svc_name_ = SERVICE_NAME
        _svc_display_name_ = SERVICE_DISPLAY
        _svc_description_ = SERVICE_DESCRIPTION

        def __init__(self, args: Any) -> None:
            super().__init__(args)
            self.stop_event = threading.Event()
            self.child: subprocess.Popen[bytes] | None = None

        def SvcDoRun(self) -> None:
            self.ReportServiceStatus(win32service.SERVICE_START_PENDING)
            with open_log() as log:
                log.write(b"onesmcp-memory: service starting\n")
                self.ReportServiceStatus(win32service.SERVICE_RUNNING)
                while not self.stop_event.is_set():
                    try:
                        command = build_command(load_config())
                        log.write(
                            ("setting up: " + " ".join(command) + "\n").encode("utf-8")
                        )
                        self.child = subprocess.Popen(
                            command,
                            env=child_environment(load_config()),
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP,
                        )
                        code = self.child.wait()
                        if self.stop_event.is_set():
                            break
                        log.write(
                            f"child exited with code {code}; restart in 5 s\n".encode()
                        )
                    except Exception as exc:  # noqa: BLE001
                        log.write(f"failed to start child: {exc!r}\n".encode())
                    self.stop_event.wait(5)

        def SvcStop(self) -> None:
            try:
                self.ReportServiceStatus(win32service.SERVICE_STOP_PENDING)
            except Exception:  # noqa: BLE001, S110
                # SCM уже отцепил сессию службы: мешать остановке это не должно.
                pass
            self.stop_event.set()
            child = self.child
            if child is not None and child.poll() is None:
                child.terminate()
                try:
                    child.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)


def ensure_python_service() -> Path:
    """Положить ``pythonservice.exe`` в корень окружения.

    pywin32 кладёт его в ``site-packages/win32``, а SCM ждёт в корне venv
    (``<venv>\\pythonservice.exe``). Без копии служба не стартует с 1053.
    """
    target = Path(sys.prefix) / "pythonservice.exe"
    if target.is_file():
        return target
    source = Path(sysconfig.get_paths()["purelib"]) / "win32" / "pythonservice.exe"
    if not source.is_file():  # pragma: no cover - зависит от сборки pywin32
        raise SystemExit(f"не найден {source}: переустановите pywin32")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())
    return target


def service_installed() -> bool:
    """Установлена ли служба: ``OpenService`` даёт 1060, если её нет."""
    if sys.platform != "win32":  # pragma: no cover
        return False
    try:
        win32serviceutil.QueryServiceStatus(SERVICE_NAME)
    except (win32api.error, OSError):
        return False
    return True


def restart_service() -> str:
    """Перезапустить службу; ``RestartService`` не умеет стартовать стоящую."""
    state = win32serviceutil.QueryServiceStatus(SERVICE_NAME)[1]
    if state == win32service.SERVICE_STOPPED:
        win32serviceutil.StartService(SERVICE_NAME)
        return "запущена"
    win32serviceutil.RestartService(SERVICE_NAME)
    return "перезапущена"


def _install_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m onesmcp_memory.winservice",
        description="Установка и управление службой Windows onesmcp-memory",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    install = sub.add_parser("install", help="установить службу с автозапуском")
    install.add_argument("--db-path", default=str(default_service_db()))
    install.add_argument("--embeddings-url", default=DEFAULT_EMBEDDINGS_URL)
    install.add_argument("--host", default="127.0.0.1")
    install.add_argument("--port", type=int, default=DEFAULT_PORT)
    install.add_argument("--colbert-max-tokens", type=int, default=DEFAULT_COLBERT_TOKENS)
    for command in ("remove", "start", "stop", "restart", "status"):
        sub.add_parser(command)
    return parser


def main(argv: list[str] | None = None) -> None:
    if sys.platform != "win32":  # pragma: no cover
        raise SystemExit("служба Windows поддерживается только на Windows")
    args = _install_parser().parse_args(argv)
    if args.command == "install":
        config = {
            "db_path": str(Path(args.db_path).resolve()),
            "embeddings_url": args.embeddings_url.rstrip("/"),
            "host": args.host,
            "port": args.port,
            "colbert_max_tokens": args.colbert_max_tokens,
        }
        save_config(config)
        ensure_python_service()
        # При запуске через `-m` модуль называется __main__, и штатный
        # GetServiceClassString пишет в реестр путь к файлу вместо имени модуля.
        module_name = __package__ or "onesmcp_memory"
        class_string = f"{module_name}.winservice.{MemoryService.__name__}"
        if service_installed():
            # Повторный CreateService даёт 1073, а конфиг к этому моменту уже
            # записан. Поэтому уже установленную службу только перенастраиваем.
            configure_service_environment()
            action = restart_service()
            print(f"служба {SERVICE_NAME} уже установлена; конфиг обновлён: {CONFIG_PATH}")
            print(f"служба {action}; журнал: {LOG_PATH}")
            return
        win32serviceutil.InstallService(
            class_string,
            SERVICE_NAME,
            SERVICE_DISPLAY,
            description=SERVICE_DESCRIPTION,
            startType=win32service.SERVICE_AUTO_START,
        )
        configure_service_environment()
        print(f"служба {SERVICE_NAME} установлена; конфиг: {CONFIG_PATH}")
        print(f"журнал: {LOG_PATH}")
    elif args.command == "remove":
        if not service_installed():
            print(f"служба {SERVICE_NAME} не установлена")
            return
        win32serviceutil.RemoveService(SERVICE_NAME)
        print(f"служба {SERVICE_NAME} удалена")
    elif args.command == "start":
        win32serviceutil.StartService(SERVICE_NAME)
    elif args.command == "stop":
        win32serviceutil.StopService(SERVICE_NAME)
    elif args.command == "restart":
        print(f"служба {restart_service()}")
    elif args.command == "status":
        state = win32serviceutil.QueryServiceStatus(SERVICE_NAME)[1]
        names = {
            win32service.SERVICE_STOPPED: "STOPPED",
            win32service.SERVICE_START_PENDING: "START_PENDING",
            win32service.SERVICE_STOP_PENDING: "STOP_PENDING",
            win32service.SERVICE_RUNNING: "RUNNING",
        }
        print(names.get(state, str(state)))


if __name__ == "__main__":
    main()
