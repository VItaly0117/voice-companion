"""Оркестратор: звук → фраза → текст → поиск → ответ. Состояние уходит в UI событиями."""

import asyncio
import logging
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from companion.audio_capture import AudioCapture
from companion.config import Settings
from companion.intent import is_followup, is_question
from companion.llm_client import (
    LlmError,
    build_prompt,
    build_system,
    create_llm,
    stop_local_server,
)
from companion.retriever import Card, Chunk, Retriever, SearchResult
from companion.stt import create_stt, load_vocab
from companion.vad import PhraseEvent, Segmenter

log = logging.getLogger(__name__)

HISTORY_SIZE = 10
TOPIC_WORDS = 12  # до 12 слов проверяем совпадение с базой, даже если нет вопросительного слова
LEVEL_EVERY = 2  # кадров; ~16 столбиков волны в секунду
SILENT_STREAM = 3.0  # с без единого кадра: устройство отвалилось, хотя поток числится живым


class Assistant:
    def __init__(self, settings: Settings, emit: Callable[[dict], None]):
        self.settings = settings
        self._emit = emit
        self._frames: asyncio.Queue[np.ndarray] = asyncio.Queue()
        # Один поток: MLX привязан к потоку, а параллельный Whisper только мешал бы сам себе
        self._stt_pool = ThreadPoolExecutor(1, "stt")
        self._search_pool = ThreadPoolExecutor(1, "search")
        self._audio_pool = ThreadPoolExecutor(1, "audio")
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
        self._retriever: Retriever | None = None
        self._ready = False
        self._listening = False
        self._speaking = False
        self._ptt = False
        self._transcribing = 0
        self._generating = False
        self._error = ""

    # --- жизненный цикл ---

    async def start(self) -> None:
        self._loop = asyncio.get_running_loop()
        self._capture = AudioCapture(
            lambda frame: self._loop.call_soon_threadsafe(self._frames.put_nowait, frame)
        )
        self._capture.boost = self.settings.mic_boost
        self._spawn(self._consume_audio())
        self._emit_state()
        # Поиск готов за секунду, распознавание — за несколько: писать вопросы можно сразу
        await asyncio.gather(self._start_search(), self._start_speech())
        self._ready = True
        if self._stt is not None:
            await self.listen(True)
        self._emit_state()

    async def _start_search(self) -> None:
        try:
            self._retriever = await self._loop.run_in_executor(
                self._search_pool, Retriever, self.settings
            )
        except Exception as error:
            log.exception("База знань: ошибка запуска")
            self._error = f"База знань: {error}"
        self._emit({"type": "examples", "examples": self._examples()})
        self._emit_state()

    async def _start_speech(self) -> None:
        try:
            await self._loop.run_in_executor(self._stt_pool, self._load_stt)
        except Exception as error:
            log.exception("Розпізнавання: ошибка запуска")
            self._error = f"Розпізнавання: {error}"

    def _load_stt(self) -> None:
        stt = create_stt(self.settings)
        stt.warmup()
        self._stt = stt

    async def close(self) -> None:
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        await self._audio(self._capture.stop)
        stop_local_server()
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
        }

    def _examples(self) -> list[str]:
        """Подсказки для пустого экрана берём из самой базы: на них точно есть ответ."""
        return [card.title for card in self._retriever.cards[:4]] if self._retriever else []

    def _settings_view(self) -> dict:
        return {**self.settings.runtime(), "stt_languages": self.settings.stt_languages}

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
        return {"status": status, "listening": self._listening, "error": self._error}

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
                    # Только свою ошибку: сообщение о сломанной базе не должно пропадать
                    if self._error.startswith("Звук:"):
                        self._error = ""
                except Exception as error:
                    log.exception("Не удалось открыть устройство ввода")
                    self._listening = False
                    self._error = f"Звук: {error}"
            elif not needed and self._capture.active:
                await self._audio(self._capture.stop)
                self._emit({"type": "level", "value": 0})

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
            try:
                frame = await asyncio.wait_for(self._frames.get(), SILENT_STREAM)
            except TimeoutError:
                # Выдернули наушники, подключили AirPods, Mac проснулся: открываем вход заново
                if self._listening or self._ptt:
                    log.warning("Звук не поступает, переоткрываю устройство ввода")
                    await self._sync_capture(restart=True)
                    self._emit_state()
                continue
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
            client = create_llm(self.settings)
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
