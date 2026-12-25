"""Запуск: uv run companion [--browser | --headless]"""

import argparse
import logging
import socket
import sys
import threading
import time
import webbrowser

import uvicorn

from companion.config import load_settings
from companion.server import create_app


def _port_busy(port: int) -> bool:
    with socket.socket() as probe:
        return probe.connect_ex(("127.0.0.1", port)) == 0


def main() -> None:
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

    settings = load_settings()
    url = f"http://127.0.0.1:{settings.port}"
    if _port_busy(settings.port):
        sys.exit(f"Порт {settings.port} занят: приложение уже запущено? Другой порт — PORT в .env")

    server = uvicorn.Server(
        uvicorn.Config(
            create_app(settings), host="127.0.0.1", port=settings.port, log_level="warning"
        )
    )
    print(f"Voice Knowledge Companion: {url}")
    if args.headless or args.browser or sys.platform != "darwin":
        if not args.headless:
            threading.Timer(1.0, webbrowser.open, (url,)).start()
        server.run()
        return

    from companion.mac_window import open_window

    # Cocoa требует главный поток себе, поэтому сервер уходит в фоновый
    thread = threading.Thread(target=server.run, name="server")
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.05)
    if server.started:
        open_window(url)
    server.should_exit = True
    thread.join()


if __name__ == "__main__":
    main()
