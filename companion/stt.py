"""Распознавание речи: сменные бэкенды с общим интерфейсом и подсказкой словаря."""

import io
import logging
import wave
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from companion.config import Settings
from companion.vad import SAMPLE_RATE

log = logging.getLogger(__name__)

# Whisper видит только 224 токена подсказки; кириллица — это примерно 2 символа на токен
PROMPT_CHARS = 420
DEFAULT_MODELS = {
    "mlx": "mlx-community/whisper-large-v3-turbo",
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

    def warmup(self) -> None:  # noqa: B027 — облачным бэкендам греть нечего
        """Грузит веса заранее, чтобы первая фраза не ждала."""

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


class MlxWhisper(SpeechToText):
    """Whisper на GPU Apple Silicon. Все вызовы обязаны идти из одного потока."""

    _net = None

    def warmup(self) -> None:
        self._transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), None)

    def _transcribe(self, audio, language):
        import mlx.core as mx
        from mlx_whisper.audio import N_SAMPLES, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode, detect_language
        from mlx_whisper.load_models import load_model

        if self._net is None:
            self._net = load_model(self.model, dtype=mx.float16)
        mel = log_mel_spectrogram(
            pad_or_trim(mx.array(audio), N_SAMPLES), n_mels=self._net.dims.n_mels
        )
        # Энкодер — основная часть времени; считаем его один раз на язык и на текст
        features = self._net.encoder(mel[None].astype(mx.float16))
        if language is None:
            _, probs = detect_language(self._net, features)
            language = self._best_language(probs[0])
        options = DecodingOptions(
            language=language, prompt=self.prompt or None, without_timestamps=True
        )
        result = decode(self._net, features, options)[0]
        return "" if _is_hallucination(result.text, result.avg_logprob) else result.text


class FasterWhisper(SpeechToText):
    _net = None

    def warmup(self) -> None:
        from faster_whisper import WhisperModel

        self._net = WhisperModel(self.model, device="auto", compute_type="int8")

    def _transcribe(self, audio, language):
        if self._net is None:
            self.warmup()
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
    if backend == "mlx":
        return MlxWhisper(**common)
    if backend == "faster_whisper":
        return FasterWhisper(**common)
    key = settings.groq_api_key if backend == "groq" else settings.openai_api_key
    return ApiWhisper(backend, key, **common)
