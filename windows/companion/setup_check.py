"""Проверка перед работой: всё ли нужное есть и что сделать, если нет. Окно показывает список."""

import asyncio
import logging
import os
import webbrowser
from collections.abc import Callable

from companion import ollama
from companion.config import Settings
from companion.llm_client import DEFAULT_MODELS, OLLAMA_PREVIOUS_MODEL

log = logging.getLogger(__name__)

TITLES = {
    "base": "База знань і пошук",
    "stt": "Розпізнавання мовлення",
    "mic": "Мікрофон",
    "llm": "Модель відповідей",
}
CLOUD_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
}


def gigabytes(done: int, total: int) -> str:
    size = f"{total / 1e9:.1f}".replace(".", ",")
    return f"{min(100, done * 100 // total)}% з {size} ГБ"


class SetupCheck:
    """Состояние проверки: пункт → статус ok, busy, warn или error."""

    def __init__(self, settings: Settings, emit: Callable[[dict], None]):
        self.settings = settings
        self._emit = emit
        self._items = {key: self._item(key, "busy", "Чекає") for key in TITLES}
        self._llm_task: asyncio.Task | None = None
        self.fallback_model = ""  # чем отвечает Ollama, пока основная не скачана
        # Две модели, грузящиеся разом, мешают друг другу занять видеопамять
        self.speech_loaded = asyncio.Event()
        self._pulling = False

    @staticmethod
    def _item(key, status, detail, action="", button=""):
        return {
            "id": key,
            "title": TITLES[key],
            "status": status,
            "detail": detail,
            "action": action,
            "button": button,
        }

    def items(self) -> list[dict]:
        return list(self._items.values())

    def set(self, key: str, status: str, detail: str, action: str = "", button: str = "") -> None:
        item = self._item(key, status, detail, action, button)
        if item != self._items[key]:
            self._items[key] = item
            self._emit({"type": "setup", "items": self.items()})

    # --- модель ответов ---

    def check_llm(self) -> None:
        # Проверка отменила бы начатое скачивание, а она идёт следом за ним сама
        if not (self._pulling and self.settings.llm_provider == "ollama"):
            self._restart(self._check_llm())

    def pull_model(self) -> None:
        self._restart(self._pull())

    def install_ollama(self) -> None:
        webbrowser.open(ollama.DOWNLOAD_URL)

    def close(self) -> None:
        if self._llm_task:
            self._llm_task.cancel()

    def _restart(self, coroutine) -> None:
        self.close()
        self._llm_task = asyncio.create_task(self._guard(coroutine))

    async def _guard(self, coroutine) -> None:
        try:
            await coroutine
        except asyncio.CancelledError:
            raise
        except Exception as error:  # проверка не должна ронять программу
            log.exception("Проверка модели ответов не удалась")
            self.set("llm", "error", str(error), "recheck", "Перевірити ще раз")

    @property
    def _model(self) -> str:
        return self.settings.llm_model or DEFAULT_MODELS["ollama"]

    async def _check_llm(self) -> None:
        provider = self.settings.llm_provider
        if provider == "none":
            self.set("llm", "ok", "Вимкнена: відповіді лише з бази")
        elif provider == "ollama":
            await self._check_ollama()
        elif os.environ.get(CLOUD_KEYS[provider]):
            self.set("llm", "ok", f"{provider}: ключ є")
        else:
            self.set(
                "llm",
                "warn",
                f"{provider}: у .env немає {CLOUD_KEYS[provider]}. "
                "Додай його й перезапусти програму. Картки з бази працюють і без ключа",
                "use_ollama",
                "Використати Ollama",
            )

    async def _check_ollama(self) -> None:
        url = self.settings.ollama_base_url
        self.set("llm", "busy", "Перевіряю Ollama")
        names = await asyncio.to_thread(ollama.installed_models, url)
        if names is None and ollama.is_local(url):
            program = ollama.find_program()
            if not program:
                self.set(
                    "llm",
                    "error",
                    "Ollama не встановлена. Встанови її й натисни «Перевірити ще раз»",
                    "install",
                    "Відкрити сайт Ollama",
                )
                return
            self.set("llm", "busy", "Запускаю Ollama")
            if await asyncio.to_thread(ollama.start_server, program, url):
                names = await asyncio.to_thread(ollama.installed_models, url)
        if names is None:
            self.set("llm", "error", f"Ollama не відповідає: {url}", "recheck", "Перевірити ще раз")
            return
        model, self.fallback_model = self._model, ""
        if not ollama.has_model(names, model):
            previous = OLLAMA_PREVIOUS_MODEL
            if self.settings.llm_model or not ollama.has_model(names, previous):
                size = " (1,4 ГБ)" if model == DEFAULT_MODELS["ollama"] else ""
                self.set(
                    "llm", "error", f"Модель {model} не завантажена{size}", "pull", "Завантажити"
                )
                return
            model = self.fallback_model = previous
        self.set("llm", "busy", "Чекаю, поки завантажиться розпізнавання")
        await self.speech_loaded.wait()
        self.set("llm", "busy", f"Завантажую {model} у пам'ять")
        await asyncio.to_thread(ollama.load_model, url, model)
        if self.fallback_model:
            self.set(
                "llm",
                "warn",
                f"Працює {model}, повільна. Швидша {self._model} займає 1,4 ГБ",
                "pull",
                "Завантажити",
            )
        else:
            self.set("llm", "ok", f"Ollama, {model}")
        while True:
            await asyncio.sleep(ollama.KEEP_WARM_EVERY)
            try:
                await asyncio.to_thread(ollama.load_model, url, model)
            except Exception:  # Ollama закрыли: об этом скажет следующий вопрос
                log.warning("Ollama перестала отвечать", exc_info=True)

    async def _pull(self) -> None:
        url, model, loop = self.settings.ollama_base_url, self._model, asyncio.get_running_loop()
        self.set("llm", "busy", f"Завантажую {model}")

        def progress(done: int, total: int) -> None:
            detail = f"Завантажую {model}: {gigabytes(done, total)}"
            loop.call_soon_threadsafe(self.set, "llm", "busy", detail)

        self._pulling = True
        try:
            await asyncio.to_thread(ollama.pull, url, model, progress)
        finally:
            self._pulling = False
        await self._check_ollama()
