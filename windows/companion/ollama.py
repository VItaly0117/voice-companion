"""Локальная Ollama: запущена ли, скачана ли модель, загружена ли в память."""

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

import httpx2 as httpx

DOWNLOAD_URL = "https://ollama.com/download"
# Без этого Ollama выгружает модель через 5 минут простоя, и следующий ответ ждёт её загрузки
KEEP_ALIVE = "10m"
KEEP_WARM_EVERY = 240


def _api(base_url: str, path: str) -> str:
    """Адрес родного API из адреса OpenAI-совместимого (…/v1)."""
    return base_url.rstrip("/").removesuffix("/v1") + path


def installed_models(base_url: str) -> list[str] | None:
    """Скачанные модели или None, если сервер не отвечает."""
    try:
        reply = httpx.get(_api(base_url, "/api/tags"), timeout=3, trust_env=False)
        reply.raise_for_status()
        return [item["name"] for item in reply.json()["models"]]
    except (httpx.HTTPError, ValueError, KeyError):
        return None


def has_model(names: list[str], model: str) -> bool:
    return model in names or f"{model}:latest" in names


def is_local(base_url: str) -> bool:
    return urlsplit(base_url).hostname in ("localhost", "127.0.0.1", "::1")


def find_program() -> str | None:
    """Путь к ollama.exe. PATH у уже открытой программы мог не обновиться после установки."""
    if found := shutil.which("ollama"):
        return found
    path = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "ollama.exe"
    return str(path) if path.is_file() else None


def start_server(program: str, base_url: str, wait: float = 30) -> bool:
    """Запускает `ollama serve` и ждёт ответа. Сервер остаётся работать после программы."""
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(
        [program, "serve"],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
    )
    deadline = time.monotonic() + wait
    while time.monotonic() < deadline:
        if installed_models(base_url) is not None:
            return True
        time.sleep(0.5)
    return False


def pull(base_url: str, model: str, on_progress: Callable[[int, int], None]) -> None:
    """Скачивает модель. Прогресс считается по файлу, который качается сейчас."""
    timeout = httpx.Timeout(30, read=300)
    with httpx.stream(
        "POST", _api(base_url, "/api/pull"), json={"model": model}, timeout=timeout, trust_env=False
    ) as reply:
        reply.raise_for_status()
        status = ""
        for line in reply.iter_lines():
            if not line:
                continue
            event = json.loads(line)
            if error := event.get("error"):
                raise RuntimeError(error)
            status = event.get("status", status)
            if event.get("total"):
                on_progress(event.get("completed", 0), event["total"])
    if status != "success":
        raise RuntimeError("завантаження перервано")


def unload(base_url: str, models: list[str]) -> None:
    """Освобождает видеопамять от наших моделей.

    Если qwen3 уже лежит в карте на 4 ГБ, Whisper туда не помещается: фраза считается 30 с.
    Так бывает при повторном запуске, пока Ollama ещё держит модель после прошлого.
    """
    if not is_local(base_url):
        return

    def loaded() -> list[str]:
        reply = httpx.get(_api(base_url, "/api/ps"), timeout=2, trust_env=False)
        names = [item["name"] for item in reply.json().get("models", [])]
        return [model for model in models if has_model(names, model)]

    try:
        for model in loaded():
            httpx.post(
                _api(base_url, "/api/generate"),
                json={"model": model, "keep_alive": 0},
                timeout=10,
                trust_env=False,
            )
        for _ in range(25):
            if not loaded():
                break
            time.sleep(0.2)
    except (httpx.HTTPError, ValueError, KeyError):
        pass  # Ollama не запущена: видеопамять и так свободна


def load_model(base_url: str, model: str) -> None:
    """Кладёт модель в память: первый ответ не ждёт этого."""
    reply = httpx.post(
        _api(base_url, "/api/generate"),
        json={"model": model, "keep_alive": KEEP_ALIVE},
        timeout=180,
        trust_env=False,
    )
    reply.raise_for_status()
