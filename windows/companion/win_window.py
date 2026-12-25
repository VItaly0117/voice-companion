"""Окно Windows: обычная рамка, внутри Edge WebView2. Тулбар рисует страница."""

import ctypes
import logging
import sys

from companion.config import Settings

log = logging.getLogger(__name__)

TITLE = "Voice Companion"
_MB_ICONERROR, _MB_ICONINFORMATION, _MB_SETFOREGROUND = 0x10, 0x40, 0x10000


class WindowApi:
    """Методы без подчёркивания доступны странице как window.pywebview.api."""

    def __init__(self, settings: Settings):
        self._settings = settings
        self._window = None

    def set_on_top(self, on: bool) -> bool:
        from System import Action

        form = self._window.native

        def apply() -> None:
            form.TopMost = bool(on)

        # Страница зовёт этот метод из фонового потока. Свойство window.on_top меняет TopMost прямо
        # отсюда, не отпуская GIL, а потоку окна он нужен для обработчиков: программа зависает
        form.Invoke(Action(apply))
        self._settings.update_runtime({"on_top": bool(on)})
        return bool(on)


def webview2_available() -> bool:
    """Без WebView2 pywebview молча берёт движок Internet Explorer, а он эту страницу не покажет."""
    try:
        from webview.platforms import winforms
    except Exception:
        # Не только ImportError: pythonnet падает по-своему, если .NET Framework сломан
        log.exception("Не удалось загрузить оконную часть")
        return False
    return winforms.renderer == "edgechromium"


def open_window(url: str, settings: Settings) -> None:
    """Блокирует главный поток, пока окно не закроют."""
    import webview

    api = WindowApi(settings)
    api._window = webview.create_window(
        TITLE,
        url,
        js_api=api,
        width=480,
        height=780,
        min_size=(400, 520),
        on_top=settings.on_top,
        text_select=True,
    )
    webview.start(gui="edgechromium" if sys.platform == "win32" else None)


def show_message(text: str, error: bool = False) -> None:
    """Системное окно с кнопкой OK. У программы без консоли другого способа что-то сказать нет."""
    icon = _MB_ICONERROR if error else _MB_ICONINFORMATION
    ctypes.windll.user32.MessageBoxW(None, text, TITLE, icon | _MB_SETFOREGROUND)
