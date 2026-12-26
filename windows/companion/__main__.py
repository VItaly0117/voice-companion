"""Запуск: uv run companion [--browser | --headless]"""

import argparse
import logging
import multiprocessing
import os
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from companion.config import FROZEN, ROOT, STATE_DIR, Settings, load_settings
from companion.server import create_app

WINDOWS = sys.platform == "win32"


def _port_busy(port: int) -> bool:
    with socket.socket() as probe:
        # Windows отвечает на закрытый порт только через 2 с
        probe.settimeout(0.3)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _redirect_output() -> None:
    """В .exe без консоли sys.stderr равен None, и на нём падают uvicorn и индикаторы загрузки."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    sys.stdout = sys.stderr = open(  # noqa: SIM115 — живёт до конца процесса
        STATE_DIR / "app.log", "w", encoding="utf-8", buffering=1
    )


def _fail(message: str) -> None:
    if FROZEN and WINDOWS:
        from companion.win_window import show_message

        show_message(message, error=True)
    sys.exit(message)


def _pick_window(settings: Settings):
    """Функция, открывающая окно, или None, если на этой системе остаётся только браузер."""
    if WINDOWS:
        from companion import win_window

        if win_window.webview2_available():
            return lambda url: win_window.open_window(url, settings)
        logging.warning("WebView2 не найден, открываю в браузере")
    return None


def _wait_in_browser(url: str) -> None:
    from companion.win_window import show_message

    webbrowser.open(url)
    show_message(
        f"Voice Companion працює у браузері: {url}\n\n"
        "Для окремого вікна встанови Microsoft Edge WebView2 Runtime.\n\n"
        "Натисни OK, щоб завершити програму."
    )


def main() -> None:
    # В сборке служебные процессы multiprocessing запускают этот же файл: без проверки
    # вместо них открывалась бы вторая копия программы
    multiprocessing.freeze_support()
    if FROZEN and sys.stderr is None:
        _redirect_output()
    parser = argparse.ArgumentParser(prog="companion", description="Voice Knowledge Companion")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--browser", action="store_true", help="открыть в браузере, а не в окне")
    mode.add_argument("--headless", action="store_true", help="только сервер")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    for noisy in ("httpx", "httpx2", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        settings = load_settings()
    except Exception as error:  # без этого программа без консоли закрылась бы молча
        logging.exception("Не удалось прочитать настройки")
        _fail(f"Помилка в налаштуваннях, перевір {ROOT / '.env'}\n\n{error}")
    url = f"http://127.0.0.1:{settings.port}"
    if _port_busy(settings.port):
        _fail(f"Порт {settings.port} занят: приложение уже запущено? Другой порт — PORT в .env")

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings), host="127.0.0.1", port=settings.port, log_level="warning"
        )
    )
    print(f"Voice Knowledge Companion: {url}")
    show = None if args.headless or args.browser else _pick_window(settings)
    if show is None and FROZEN and WINDOWS and not args.headless:
        # Консоли с Ctrl+C нет, поэтому программу завершает кнопка в системном окне
        show = _wait_in_browser
    if show is None:
        if not args.headless:
            threading.Timer(1.0, webbrowser.open, (url,)).start()
        server.run()
        return

    # Окну нужен главный поток, поэтому сервер уходит в фоновый
    thread = threading.Thread(target=server.run, name="server")
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.05)
    started = server.started
    try:
        if started:
            show(url)
    finally:
        server.should_exit = True
        thread.join(timeout=5)
    if not started:
        _fail(f"Сервер не запустился на порту {settings.port}. Другой порт — PORT в .env")
    # Обычный выход ждёт рабочие потоки: распознавание или загрузка моделей держали бы процесс
    # без окна, а с ним и порт. Настройки к этому моменту уже на диске
    logging.shutdown()
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
