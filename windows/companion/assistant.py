"""Оркестратор: звук → фраза → текст → поиск → ответ. Состояние уходит в UI событиями."""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from companion import ollama
from companion.audio_capture import AudioCapture, init_audio_thread
from companion.config import Settings
from companion.intent import is_followup, is_question
from companion.llm_client import (
    DEFAULT_MODELS,
    OLLAMA_PREVIOUS_MODEL,
    LlmError,
    build_prompt,
    build_system,
    create_llm,
)
from companion.models import replace_links
from companion.retriever import Card, Chunk, Retriever, SearchResult
from companion.setup_check import SetupCheck, gigabytes
from companion.stt import load_stt, load_vocab
from companion.vad import PhraseEvent, Segmenter

log = logging.getLogger(__name__)

HISTORY_SIZE = 10
TOPIC_WORDS = 12  # до 12 слов проверяем совпадение с базой, даже если нет вопросительного слова
LEVEL_EVERY = 2  # кадров; ~16 столбиков волны в секунду
MIC_CHECK_SEC = 3


class Assistant:
    def __init__(self, settings: Settings, emit: Callable[[dict], None]):
        self.settings = settings
        self._emit = emit
        self._frames: asyncio.Queue[np.ndarray] = asyncio.Queue()
        # Один поток: параллельный Whisper только мешал бы сам себе
        self._stt_pool = ThreadPoolExecutor(1, "stt")
        self._search_pool = ThreadPoolExecutor(1, "search")
        self._audio_pool = ThreadPoolExecutor(1, "audio", initializer=init_audio_thread)
        self._audio_lock = asyncio.Lock()
        self._segmenter = Segmenter(settings.vad_pause, settings.vad_threshold)
        self._speculative: tuple[tuple[int, int], asyncio.Task] | None = None
        self._tasks: set[asyncio.Task] = set()
        self._answer_task: asyncio.Task | None = None
        self._history: deque[dict] = deque(maxlen=HISTORY_SIZE)
        self._chunks: dict[int, list[Chunk]] = {}
        self._cards: dict[int, list[Card]] = {}
        self._prev_context: dict[int, list[tuple[str, str]]] = {}
        self._next_id = 1
        self._stt = None
        self._stt_backend = settings.stt_backend  # что просили при последней загрузке
        self._retriever: Retriever | None = None
        self._ready = False
        self._listen_after_load = True
        self._listening = False
        self._speaking = False
        self._ptt = False
        self._transcribing = 0
        self._generating = False
        self._error = ""
        self._progress: tuple[int, int] | None = None
        self._setup = SetupCheck(settings, emit)
        self._frame_count = 0

    # --- жизненный цикл ---

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._capture = AudioCapture(
            lambda frame: self._loop.call_soon_threadsafe(self._frames.put_nowait, frame)
        )
        self._capture.boost = self.settings.mic_boost
        self._spawn(self._consume_audio())
        self._setup.check_llm()
        self._spawn(self._check_mic())
        self._spawn(self._watch_microphone())
        await self._loop.run_in_executor(self._stt_pool, self._repair_cache)
        await self.load_models()

    async def load_models(self) -> None:
        """Грузит то, чего ещё нет. Кнопка в окне зовёт это же после неудачи."""
        self._ready, self._error = False, ""
        self._emit_state()
        listen = self._listen_after_load
        self._stt_backend = self.settings.stt_backend
        jobs = {}
        if self._retriever is None:
            jobs["База знань"] = (self._search_pool, self._load_retriever)
            self._setup.set("base", "busy", "Завантажую (перший запуск качає 0,2 ГБ)")
        if self._stt is None:
            jobs["Розпізнавання"] = (self._stt_pool, self._load_stt)
            self._setup.set("stt", "busy", "Завантажую модель")
        results = await asyncio.gather(
            *(self._loop.run_in_executor(pool, load) for pool, load in jobs.values()),
            return_exceptions=True,
        )
        errors = []
        for name, result in zip(jobs, results, strict=True):
            if isinstance(result, BaseException):
                log.error("%s: ошибка запуска", name, exc_info=result)
                errors.append(f"{name}: {result}")
        self._error = "\n".join(errors)
        self._ready = True
        self._report_models(dict(zip(jobs, results, strict=True)))
        self._emit({"type": "examples", "examples": self._examples()})
        self._emit({"type": "settings", "settings": self._settings_view()})
        if self._stt_backend != self.settings.stt_backend:
            # Пока модель грузилась, в настройках выбрали другую
            await self._switch_stt()
            return
        if self._stt is not None and listen:
            await self.listen(True)
        self._emit_state()

    async def _switch_stt(self) -> None:
        """Выгружает модель распознавания и грузит выбранную в настройках."""
        self._ready = False
        self._setup.speech_loaded.clear()
        if self._stt is not None:
            await self.push_to_talk(False)
            await self.listen(False)
            self._stt = None
        await self.load_models()

    def _report_models(self, results: dict) -> None:
        retry = ("load", "Завантажити ще раз")
        if self._retriever is None:
            self._setup.set("base", "error", str(results.get("База знань", "")), *retry)
        else:
            cards, chunks = len(self._retriever.cards), len(self._retriever.chunks)
            self._setup.set("base", "ok", f"Карток: {cards}, фрагментів конспекту: {chunks}")
        if self._stt is None:
            self._setup.set("stt", "error", str(results.get("Розпізнавання", "")), *retry)
        elif self._stt.note:
            detail = f"{self._stt.label}: {self._stt.note}"
            self._setup.set("stt", "warn", detail, "reload_stt", "Спробувати ще раз")
        else:
            self._setup.set("stt", "ok", self._stt.label)
        self._setup.speech_loaded.set()
        # Модель ответов выгружали ради распознавания: возвращаем
        if self.settings.llm_provider == "ollama":
            self._setup.check_llm()

    async def _check_mic(self) -> None:
        try:
            devices = await self._audio(self._capture.devices)
        except Exception as error:
            log.exception("Не удалось получить список устройств")
            self._setup.set("mic", "error", str(error), "recheck", "Перевірити ще раз")
            return
        names = [device["name"] for device in devices]
        chosen = self.settings.audio_device
        if not names:
            self._setup.set(
                "mic",
                "error",
                "Не знайдено. Підключи мікрофон і дозволь доступ у параметрах Windows",
                "recheck",
                "Перевірити ще раз",
            )
        elif chosen and chosen not in names:
            self._setup.set(
                "mic", "warn", f"«{chosen}» не підключений", "recheck", "Перевірити ще раз"
            )
        else:
            self._setup.set("mic", "ok", chosen or "Стандартний мікрофон")

    def fix(self, action: str) -> None:
        """Кнопка в списке проверки."""
        match action:
            case "load":
                self.retry_load()
            case "reload_stt" if self._ready:
                self._ready = False
                self._spawn(self._switch_stt())
            case "pull":
                self._setup.pull_model()
            case "install":
                self._setup.install_ollama()
            case "recheck":
                self._setup.check_llm()
                self._spawn(self._check_mic())
                if self._stt is None or self._retriever is None:
                    self.retry_load()

    def retry_load(self) -> None:
        # В фоне: иначе окно не могло бы ничего прислать, пока модель качается
        if self._ready:
            self._ready = False
            self._spawn(self.load_models())

    @staticmethod
    def _repair_cache() -> None:
        try:
            replace_links()
        except OSError:
            log.exception("Не удалось убрать ссылки из кэша моделей")

    def _load_retriever(self) -> None:
        self._retriever = Retriever(self.settings)

    def _free_video_memory(self) -> None:
        model = self.settings.llm_model or DEFAULT_MODELS["ollama"]
        ollama.unload(self.settings.ollama_base_url, [model, OLLAMA_PREVIOUS_MODEL])

    def _load_stt(self) -> None:
        self._free_video_memory()
        try:
            self._stt = load_stt(self.settings, self._on_download)
        finally:
            self._progress = None

    def _on_download(self, done: int, total: int) -> None:
        """Вызывается из потоков загрузки на каждый кусок, а в окне меняются только проценты."""
        before, self._progress = self._progress, (done, total)
        if total and (not before or before[0] * 100 // total != done * 100 // total):
            self._loop.call_soon_threadsafe(self._emit_state)
            detail = f"Завантажую модель: {gigabytes(done, total)}"
            self._loop.call_soon_threadsafe(self._setup.set, "stt", "busy", detail)

    async def close(self) -> None:
        self._setup.close()
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._audio(self._capture.stop)
        # Иначе модель ещё 10 минут занимает видеокарту после выхода
        await asyncio.to_thread(self._free_video_memory)
        for pool in (self._stt_pool, self._search_pool, self._audio_pool):
            pool.shutdown(wait=False, cancel_futures=True)

    def _spawn(self, coroutine) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self._tasks.add(task)
        task.add_done_callback(self._on_task_done)
        return task

    def _on_task_done(self, task: asyncio.Task) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception():
            log.error("Ошибка в фоновой задаче", exc_info=task.exception())
            self._fail(str(task.exception()))

    # --- состояние для UI ---

    def snapshot(self) -> dict:
        return {
            "type": "snapshot",
            "state": self._state(),
            "settings": self._settings_view(),
            "history": list(self._history),
            "examples": self._examples(),
            "setup": self._setup.items(),
        }

    def _examples(self) -> list[str]:
        """Подсказки для пустого экрана берём из самой базы: на них точно есть ответ."""
        return [card.title for card in self._retriever.cards[:4]] if self._retriever else []

    def _settings_view(self) -> dict:
        view = {**self.settings.runtime(), "stt_languages": self.settings.stt_languages}
        view["stt_label"] = self._stt.label if self._stt else ""
        if self._stt and not self._stt.uses_language:
            # Модель определяет язык сама: в окне остаётся только «Автоматично»
            view.update(stt_languages=[], stt_language="auto")
        return view

    def _state(self) -> dict:
        if not self._ready:
            status = "loading"
        elif self._transcribing:
            status = "transcribing"
        elif self._generating:
            status = "generating"
        elif self._speaking or self._ptt:
            status = "hearing"
        else:
            status = "listening" if self._listening else "paused"
        return {
            "status": status,
            "listening": self._listening,
            "error": self._error,
            "progress": self._progress,
            "retry": self._ready and (self._stt is None or self._retriever is None),
        }

    def _emit_state(self) -> None:
        self._emit({"type": "state", "state": self._state()})

    def _fail(self, message: str) -> None:
        self._error = message
        self._emit_state()

    # --- звук ---

    async def _audio(self, func, *args):
        return await self._loop.run_in_executor(self._audio_pool, func, *args)

    async def _sync_capture(self, restart: bool = False) -> None:
        """Микрофон открыт, только пока включено прослушивание или зажат push-to-talk."""
        async with self._audio_lock:
            needed = self._listening or self._ptt
            if needed and (restart or not self._capture.active):
                try:
                    await self._audio(self._capture.start, self.settings.audio_device)
                    self._error = ""
                except Exception as error:
                    log.exception("Не удалось открыть устройство ввода")
                    self._listening = False
                    self._error = f"Звук: {error}"
                    self._setup.set("mic", "error", str(error), "recheck", "Перевірити ще раз")
            elif not needed and self._capture.active:
                await self._audio(self._capture.stop)
                self._emit({"type": "level", "value": 0})

    async def _watch_microphone(self) -> None:
        """Выдернутый микрофон не даёт ошибки, кадры просто перестают приходить."""
        seen, stalled = -1, 0
        while True:
            await asyncio.sleep(MIC_CHECK_SEC)
            if not (self._listening or self._ptt):
                stalled = 0
                continue
            stalled = stalled + 1 if self._frame_count == seen else 0
            seen = self._frame_count
            if stalled < 2:
                continue
            stalled = 0
            log.warning("Микрофон перестал присылать звук, открываю заново")
            async with self._audio_lock:
                await self._audio(self._capture.stop)
            # Пока поток закрыт, список устройств перечитывается с учётом отключённых
            await self._audio(self._capture.devices)
            await self._sync_capture()
            await self._check_mic()
            self._emit_state()

    async def devices(self) -> None:
        self._emit({"type": "devices", "devices": await self._audio(self._capture.devices)})

    async def listen(self, on: bool) -> None:
        if on and self._stt is None:
            return
        self._listening = on
        if not self._ptt:
            self._segmenter.reset()
            self._speaking = False
        await self._sync_capture()
        self._emit_state()

    async def push_to_talk(self, down: bool) -> None:
        if self._stt is None or down == self._ptt:
            return
        self._ptt = down
        if down:
            self._handle(self._segmenter.press())
            await self._sync_capture()
        else:
            # Кадры, записанные до отпускания, должны попасть в фразу
            while not self._frames.empty():
                self._handle(self._segmenter.feed(self._frames.get_nowait()))
            self._handle(self._segmenter.release())
            await self._sync_capture()
        self._emit_state()

    async def _consume_audio(self) -> None:
        count, peak = 0, 0.0
        while True:
            frame = await self._frames.get()
            self._frame_count += 1
            if not (self._listening or self._ptt):
                continue
            peak = max(peak, float(np.sqrt(np.mean(frame**2))))
            count += 1
            if count % LEVEL_EVERY == 0:
                self._emit({"type": "level", "value": round(min(1.0, peak * 8), 2)})
                peak = 0.0
            self._handle(self._segmenter.feed(frame))

    def _handle(self, events: list[PhraseEvent]) -> None:
        for event in events:
            if event.kind == "start":
                self._speaking = True
            elif event.kind == "discard":
                self._speaking = False
            elif event.kind == "pause":
                self._speculate(event)
                continue
            else:
                self._speaking = False
                self._spawn(self._finish_phrase(event, self._speech_end(event)))
            self._emit_state()

    def _speech_end(self, event: PhraseEvent) -> float:
        """Задержку считаем от конца речи, а не от конца паузы: так её чувствует человек."""
        return time.perf_counter() - (0 if event.manual else self.settings.vad_pause)

    # --- распознавание ---

    def _speculate(self, event: PhraseEvent) -> None:
        """Распознаём уже на короткой паузе: если речь не продолжится, текст готов заранее."""
        if self._speculative:
            self._speculative[1].cancel()
        self._speculative = (event.key, self._spawn(self._transcribe(event, partial=True)))

    async def _transcribe(self, event: PhraseEvent, partial: bool) -> tuple[str, int]:
        if self._stt is None:  # модель как раз меняют на другую
            return "", 0
        started = time.perf_counter()
        text = await self._loop.run_in_executor(
            self._stt_pool, self._stt.transcribe, event.audio, self.settings.stt_language
        )
        elapsed = round((time.perf_counter() - started) * 1000)
        if partial and text:
            self._emit({"type": "transcript", "text": text, "final": False})
        return text, elapsed

    async def _finish_phrase(self, event: PhraseEvent, speech_end: float) -> None:
        speculative, self._speculative = self._speculative, None
        self._transcribing += 1
        self._emit_state()
        try:
            if speculative and speculative[0] == event.key:
                text, stt_ms = await speculative[1]
            else:
                if speculative:
                    speculative[1].cancel()
                text, stt_ms = await self._transcribe(event, partial=False)
        finally:
            self._transcribing -= 1
            self._emit_state()
        if not text:
            return
        relevant = event.manual or self.settings.answer_on == "all" or is_question(text)
        if not relevant and self._retriever and len(text.split()) <= TOPIC_WORDS:
            # «Теорема Гаусса» — тоже запрос, если такая карточка точно есть
            found = await self._loop.run_in_executor(
                self._search_pool, self._retriever.search, text
            )
            relevant = found.confident
        self._emit({"type": "transcript", "text": text, "final": True, "question": relevant})
        if relevant:
            self.ask(text, speech_end, stt_ms)

    # --- ответ ---

    def ask(self, question: str, started: float | None = None, stt_ms: int | None = None) -> None:
        question = question.strip()
        if not question:
            return
        if self._retriever is None:
            if self._ready:
                self._fail(self._error or "База знань не завантажена")
            return
        self._start_answer(self._answer(question, started or time.perf_counter(), stt_ms))

    def expand(self, entry_id: int) -> None:
        """Дополнить показанную карточку ответом LLM."""
        entry = next((e for e in self._history if e["id"] == entry_id), None)
        if entry:
            self._start_answer(self._generate(entry, time.perf_counter()))

    def _start_answer(self, coroutine) -> None:
        if self._answer_task:
            self._answer_task.cancel()
        self._answer_task = self._spawn(coroutine)
        if self._generating:
            # Новый вопрос может обойтись карточкой, и сбросить статус будет уже некому
            self._generating = False
            self._emit_state()

    def _contextual_query(self, question: str) -> str:
        prev = self._history[0]
        if prev.get("card"):
            topic = prev["card"]["title"]
        elif chunks := self._chunks.get(prev["id"]):
            topic = chunks[0].title
        else:
            topic = prev["question"]
        return f"{topic}. {question}"

    @staticmethod
    def _prefer_context(found: SearchResult, ctx: SearchResult, followup: bool) -> bool:
        if followup and not found.confident:
            return ctx.confidence > found.confidence or (ctx.grounded and not found.grounded)
        if followup and found.confidence < 0.75:
            return ctx.confidence > found.confidence + 0.08
        return not found.confident and found.confidence < 0.45 and ctx.confident

    def _recent_qa(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for item in reversed(list(self._history)[:2]):
            if item.get("card"):
                ans = item["card"].get("say", "")
            elif item.get("text"):
                ans = item["text"]
            elif item.get("notes"):
                ans = item["notes"][0].get("text", "")
            else:
                ans = ""
            pairs.append((item["question"], ans))
        return pairs

    async def _answer(self, question: str, started: float, stt_ms: int | None) -> None:
        found = await self._loop.run_in_executor(
            self._search_pool, self._retriever.search, question
        )
        followup = is_followup(question)
        prev_card = (
            self._history[0]["card"]["title"]
            if self._history and self._history[0].get("card")
            else None
        )
        if self._history and (followup or not found.confident):
            ctx_query = self._contextual_query(question)
            ctx = await self._loop.run_in_executor(
                self._search_pool, self._retriever.search, ctx_query
            )
            # К запросу приклеено название прошлой карточки, и посторонний вопрос находит её же
            echo = not followup and ctx.card and ctx.card.title == prev_card
            if not echo and self._prefer_context(found, ctx, followup):
                found = ctx
        self._error = ""
        same_card_followup = bool(
            followup and found.confident and found.card and found.card.title == prev_card
        )
        instant_notes = (
            [{"heading": c.heading, "text": c.text} for c in found.chunks[:1]]
            if found.chunks and ((not found.confident and found.grounded) or same_card_followup)
            else []
        )
        prev_context = self._recent_qa()
        entry = {
            "id": self._next_id,
            "question": question,
            "card": found.card.view() if found.confident else None,
            "confidence": found.confidence,
            "related": found.related,
            "grounded": found.confident or found.grounded,
            "notes": instant_notes,
            "text": "",
            "notice": "",
            "pending": False,
            "timing": {"stt": stt_ms, "search": found.elapsed_ms},
        }
        self._next_id += 1
        if len(self._history) == HISTORY_SIZE:
            dropped = self._history[-1]["id"]
            self._chunks.pop(dropped, None)
            self._cards.pop(dropped, None)
            self._prev_context.pop(dropped, None)
        self._history.appendleft(entry)
        self._chunks[entry["id"]] = found.chunks
        self._cards[entry["id"]] = found.neighbors
        self._prev_context[entry["id"]] = prev_context

        # Локальная Ollama (gemma3:4b) медленная и путается в физике: если конспект уже найден,
        # показываем его мгновенно и не ждём 20 с (кнопка «Доповнити» остаётся в UI)
        skip_slow_local = (
            self.settings.llm_provider == "ollama"
            and self.settings.llm_mode == "fallback"
            and found.grounded
        )
        # Вопрос вне базы модель натягивает на физику («два плюс два» — сложение векторов),
        # поэтому сама она не запускается: страница предложит кнопку
        needs_llm = self.settings.llm_mode == "parallel" or (
            not found.confident and found.grounded and not skip_slow_local
        )
        if found.confident or not needs_llm:
            entry["timing"]["total"] = _ms_since(started)
        if needs_llm:
            await self._generate(entry, started)
        else:
            self._emit({"type": "answer", "entry": entry})

    async def _generate(self, entry: dict, started: float) -> None:
        entry.update(text="", notice="", notes=[], pending=True)
        self._emit({"type": "answer", "entry": entry})
        self._generating = True
        self._emit_state()
        chunks = self._chunks[entry["id"]]
        local = self.settings.llm_provider == "ollama"
        prompt_chunks = chunks[:1] if local else chunks[:2]
        history = self._prev_context.get(entry["id"])
        try:
            client = create_llm(self.settings, self._setup.fallback_model)
            if client is None:
                raise LlmError("Модель вимкнено")
            path = self.settings.local_prompt_path
            if not (local and path.exists()):
                path = self.settings.system_prompt_path
            role = path.read_text(encoding="utf-8")
            system = build_system(role, entry["question"], compact=local)
            cards = self._cards.get(entry["id"], [])
            prompt = build_prompt(entry["question"], prompt_chunks, history, cards, local)
            async for token in client.stream(system, prompt):
                if not entry["text"]:
                    first = _ms_since(started)
                    entry["timing"]["llm"] = first
                    entry["timing"].setdefault("total", first)
                entry["text"] += token
                self._emit({"type": "token", "id": entry["id"], "text": token})
            if not entry["text"]:
                raise LlmError("Модель повернула порожню відповідь")
        except (LlmError, OSError) as error:
            entry["notice"] = str(error)
            if self.settings.llm_provider == "ollama":
                self._setup.check_llm()  # запустит Ollama, если её закрыли
            if not entry["text"] and not entry["card"]:
                # Без LLM полезнее показать найденное в конспекте, чем пустой экран
                entry["notes"] = [{"heading": c.heading, "text": c.text} for c in chunks[:2]]
                entry["timing"].setdefault("total", _ms_since(started))
        except asyncio.CancelledError:
            entry["notice"] = "Перервано наступним питанням"
            raise
        finally:
            entry["pending"] = False
            # Отменённую генерацию уже сменила новая: её статус трогать нельзя
            if self._answer_task in (None, asyncio.current_task()):
                self._generating = False
                self._emit_state()
            self._emit({"type": "done", "entry": entry})

    # --- настройки ---

    async def update_settings(self, changes: dict) -> None:
        changed = self.settings.update_runtime(changes)
        if "mic_boost" in changed:
            self._capture.boost = self.settings.mic_boost
        if "vad_pause" in changed:
            self._segmenter.pause = self.settings.vad_pause
        if "audio_device" in changed:
            self._segmenter.reset()
            self._speaking = False
            await self._sync_capture(restart=True)
        if "llm_provider" in changed:
            self._setup.check_llm()
        if "audio_device" in changed:
            self._spawn(self._check_mic())
        if "stt_backend" in changed and self._ready:
            self._ready = False
            self._listen_after_load = self._listening or self._stt is None
            self._spawn(self._switch_stt())
        self._emit({"type": "settings", "settings": self._settings_view()})
        self._emit_state()

    async def reload_knowledge(self) -> None:
        """Перечитать базу и словарь с диска без перезапуска."""
        try:
            if self._retriever is None:
                self._retriever = await self._loop.run_in_executor(
                    self._search_pool, Retriever, self.settings
                )
            else:
                await self._loop.run_in_executor(self._search_pool, self._retriever.reload)
        except (ValueError, OSError) as error:
            self._fail(f"База знань: {error}")
            return
        if self._stt:
            self._stt.set_vocab(load_vocab(self.settings.vocab_path))
        self._error = ""
        self._emit(
            {
                "type": "reloaded",
                "cards": len(self._retriever.cards),
                "chunks": len(self._retriever.chunks),
            }
        )
        self._emit({"type": "examples", "examples": self._examples()})
        self._emit_state()


def _ms_since(started: float) -> int:
    return round((time.perf_counter() - started) * 1000)
