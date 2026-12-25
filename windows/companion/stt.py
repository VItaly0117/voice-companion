"""Распознавание речи: сменные бэкенды с общим интерфейсом и подсказкой словаря."""

import ctypes
import io
import logging
import os
import sys
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np

from companion.config import Settings
from companion.models import whisper_path
from companion.vad import SAMPLE_RATE

log = logging.getLogger(__name__)

# Whisper видит только 224 токена подсказки; кириллица — это примерно 2 символа на токен
PROMPT_CHARS = 420
DEFAULT_MODELS = {
    "faster_whisper": "large-v3-turbo",
    "groq": "whisper-large-v3-turbo",
    "openai": "gpt-transcribe",
}
# verbose_json отдаёт язык словом, а не кодом
LANGUAGE_NAMES = {"uk": "ukrainian", "ru": "russian", "en": "english"}


def load_vocab(path: Path) -> list[str]:
    if not path.exists():
        log.warning("Словарь %s не найден, распознаю без подсказки", path)
        return []
    lines = (line.strip() for line in path.read_text(encoding="utf-8").splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def vocab_prompt(terms: list[str]) -> str:
    kept, length = [], 0
    for term in terms:
        length += len(term) + 2
        if length > PROMPT_CHARS:
            log.warning(
                "В подсказку STT вошло %d терминов из %d: лимит Whisper — 224 токена",
                len(kept),
                len(terms),
            )
            break
        kept.append(term)
    return ", ".join(kept)


class SpeechToText(ABC):
    def __init__(self, model: str, languages: list[str], vocab: list[str]):
        self.model = model
        self.languages = languages
        self.set_vocab(vocab)

    def set_vocab(self, vocab: list[str]) -> None:
        self.vocab = vocab
        self.prompt = vocab_prompt(vocab)

    def warmup(self, on_progress: Callable[[int, int], None]) -> None:  # noqa: B027
        """Скачивает и грузит веса заранее, чтобы первая фраза не ждала. Облаку греть нечего."""

    def transcribe(self, audio: np.ndarray, language: str = "auto") -> str:
        text = self._transcribe(audio, None if language == "auto" else language).strip()
        # Whisper иногда отдаёт всю фразу капсом
        return text.capitalize() if text.isupper() and " " in text else text

    @abstractmethod
    def _transcribe(self, audio: np.ndarray, language: str | None) -> str: ...

    def _best_language(self, probs: dict[str, float]) -> str:
        """На коротких фразах Whisper путает украинский с соседями, поэтому выбор ограничен."""
        return max(self.languages, key=lambda code: probs.get(code, 0.0))


def _is_hallucination(text: str, logprob: float) -> bool:
    """На шуме Whisper выдаёт слово из подсказки. no_speech_prob у turbo всегда около нуля."""
    return logprob < -0.9 or (len(text.split()) <= 1 and logprob < -0.35)


def _cuda_ready() -> bool:
    """Есть ли видеокарта NVIDIA вместе с библиотеками CUDA 12 и cuDNN 9.

    Драйвер их не содержит, а без cuDNN CTranslate2 роняет весь процесс, а не бросает исключение.
    Поэтому на Windows библиотеки проверяются до загрузки модели.
    """
    import ctranslate2

    if not ctranslate2.get_cuda_device_count():
        return False
    if sys.platform != "win32":
        return True
    # Пакеты nvidia-* лежат рядом с ctranslate2 и в .venv, и в собранном .exe
    folders = [str(p) for p in Path(ctranslate2.__file__).parent.parent.glob("nvidia/*/bin")]
    os.environ["PATH"] = os.pathsep.join([*folders, os.environ.get("PATH", "")])
    try:
        for name in ("cublas64_12.dll", "cudnn_ops64_9.dll", "cudnn_cnn64_9.dll"):
            # winmode=0 — обычный порядок поиска вместе с PATH, как у самого CTranslate2
            ctypes.WinDLL(name, winmode=0)
    except OSError as error:
        log.warning("Есть видеокарта NVIDIA, но нет библиотек CUDA, считаю на CPU: %s", error)
        return False
    return True


class FasterWhisper(SpeechToText):
    _net = None

    def warmup(self, on_progress: Callable[[int, int], None]) -> None:
        self._path = whisper_path(self.model, on_progress)
        if _cuda_ready():
            try:
                self._load("cuda")
                return
            except (RuntimeError, ValueError):
                # Мало видеопамяти или слишком старая карта: на CPU медленнее, но работает
                log.exception("Модель не запустилась на видеокарте, считаю на CPU")
        self._load("cpu")

    def _load(self, device: str) -> None:
        from faster_whisper import WhisperModel

        self._net = WhisperModel(
            self._path,
            device=device,
            compute_type="int8",
            # По умолчанию CTranslate2 берёт не больше 4 потоков, даже если ядер вдвое больше
            cpu_threads=max(4, (os.cpu_count() or 4) // 2),
        )
        # Нехватка памяти и библиотек видна только на первом проходе, а не при загрузке
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32), self.languages[0])
        log.info("Whisper %s: %s", self.model, device)

    def _transcribe(self, audio, language):
        return self._run(audio, language)

    def _run(self, audio, language):
        options = {
            "beam_size": 1,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "without_timestamps": True,
            "initial_prompt": self.prompt or None,
        }
        segments, info = self._net.transcribe(audio, language=language, **options)
        if language is None and info.language not in self.languages:
            best = self._best_language(dict(info.all_language_probs or []))
            segments, _ = self._net.transcribe(audio, language=best, **options)
        return "".join(s.text for s in segments if not _is_hallucination(s.text, s.avg_logprob))


class ApiWhisper(SpeechToText):
    def __init__(self, provider: str, api_key: str, **kwargs):
        super().__init__(**kwargs)
        from openai import OpenAI

        if not api_key:
            raise RuntimeError(f"Для STT_BACKEND={provider} потрібен {provider.upper()}_API_KEY")
        base_url = "https://api.groq.com/openai/v1" if provider == "groq" else None
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=15, max_retries=1)

    def _transcribe(self, audio, language):
        file = ("phrase.wav", _to_wav(audio))
        if "whisper" not in self.model:
            # У gpt-transcribe вместо language/prompt списки languages и keywords
            keywords = [term for term in self.vocab if not set(term) & set("<>")]
            return self._client.audio.transcriptions.create(
                model=self.model,
                file=file,
                extra_body={
                    "languages": [language] if language else self.languages,
                    "keywords": keywords,
                },
            ).text

        def request(code: str | None):
            hint = {"language": code} if code else {}
            return self._client.audio.transcriptions.create(
                model=self.model,
                file=file,
                prompt=self.prompt,
                temperature=0,
                response_format="verbose_json",
                **hint,
            )

        result = request(language)
        allowed = {LANGUAGE_NAMES.get(code, code) for code in self.languages}
        if language is None and result.language.lower() not in allowed | set(self.languages):
            result = request(self.languages[0])
        return result.text


def _to_wav(audio: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as file:
        file.setnchannels(1)
        file.setsampwidth(2)
        file.setframerate(SAMPLE_RATE)
        file.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())
    return buffer.getvalue()


def create_stt(settings: Settings) -> SpeechToText:
    backend = settings.stt_backend
    common = {
        "model": settings.stt_model or DEFAULT_MODELS[backend],
        "languages": settings.stt_languages,
        "vocab": load_vocab(settings.vocab_path),
    }
    if backend == "faster_whisper":
        return FasterWhisper(**common)
    key = settings.groq_api_key if backend == "groq" else settings.openai_api_key
    return ApiWhisper(backend, key, **common)
