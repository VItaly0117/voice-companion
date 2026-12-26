"""Распознавание речи: сменные бэкенды с общим интерфейсом и подсказкой словаря."""

import io
import logging
import math
import re
import wave
import zlib
from abc import ABC, abstractmethod
from dataclasses import replace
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


# Whisper продолжает подсказку в её же духе. С вопросами в конце короткие фразы распознаются
# заметно лучше, а на одном шуме он перестаёт выдавать слова из словаря
ASK = "Що таке це поле? Яка величина? Чому так відбувається? Як це визначається?"


def vocab_prompt(terms: list[str]) -> str:
    kept, length = [], 0
    for term in terms:
        length += len(term) + 2
        if length > PROMPT_CHARS - len(ASK):
            log.warning(
                "В подсказку STT вошло %d терминов из %d: лимит Whisper — 224 токена",
                len(kept),
                len(terms),
            )
            break
        kept.append(term)
    return f"{', '.join(kept)}. {ASK}" if kept else ASK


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


# Концовки роликов из обучающих данных: Whisper «слышит» их в тишине и очень в них уверен
_CREDITS = re.compile(
    r"дякую за (?:перегляд|увагу)|спасибо за (?:просмотр|внимание)|продолжение следует|"
    r"далі буде|субтитр|підписуйтесь на|подписывайтесь на|thanks for watching",
    re.I,
)


def _is_hallucination(text: str, logprob: float) -> bool:
    """На шуме Whisper выдаёт слово из подсказки. no_speech_prob у turbo всегда около нуля."""
    if _CREDITS.search(text) and len(text.split()) <= 8:
        return True
    return logprob < -0.9 or (len(text.split()) <= 1 and logprob < -0.35)


# Один и тот же кусок четыре и больше раз подряд: «щістістісті…», «3, 3, 3, 3»
_REPEAT = re.compile(r"(.{2,40}?)\1{3,}", re.DOTALL)


def _words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _looped(text: str, seconds: float) -> bool:
    """Зацикливание («Френеля Френеля Френеля…»): от укороченного окна или неразборчивой речи."""
    if _REPEAT.search(text):
        return True
    words = _words(text)
    if len(words) > 4 + seconds * 4.5:
        return True
    for size in (1, 2, 3):
        for i in range(len(words) - 2 * size + 1):
            piece = words[i : i + size]
            if piece == words[i + size : i + 2 * size] and (size > 1 or len(piece[0]) > 3):
                return True
    raw = text.encode()
    return len(raw) > 60 and len(raw) / len(zlib.compress(raw)) > 2.2


class MlxWhisper(SpeechToText):
    """Whisper на GPU Apple Silicon. Все вызовы обязаны идти из одного потока.

    Whisper дополняет любую фразу тишиной до 30 с, и на M2 энкодер тратит на это около секунды.
    Здесь окно берётся по длине фразы, но не короче MIN_CTX: на 111 озвученных вопросах это
    0,86 с вместо 1,35 с при той же точности, а ещё более короткие окна начинают зацикливаться.
    """

    _net = None
    MIN_CTX = 768  # кадров энкодера по 20 мс, то есть 15 с
    FULL_CTX = 1500

    def warmup(self) -> None:
        # Один проход на тишине в несколько токенов. Через _transcribe нельзя: на тишине модель
        # зацикливается на подсказке, и запуск ждал бы лишние секунды
        self._load()
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32), None, self.MIN_CTX, sample_len=4)

    def _load(self) -> None:
        import mlx.core as mx
        from mlx_whisper.load_models import load_model

        if self._net is None:
            # По умолчанию MLX не отдаёт системе рабочие буферы: после первых фраз это 2 ГБ
            # мёртвого груза. С потолком 256 МБ скорость та же
            mx.set_cache_limit(256 * 1024 * 1024)
            self._net = load_model(self.model, dtype=mx.float16)
            self._dims = self._net.dims

    def _transcribe(self, audio, language):
        self._load()
        seconds = len(audio) / SAMPLE_RATE
        # Секунда запаса и округление вверх: у самой кромки окна модель путается чаще
        ctx = min(self.FULL_CTX, max(self.MIN_CTX, math.ceil((seconds + 1) * 50 / 64) * 64))
        text = self._run(audio, language, ctx)
        if _looped(text, seconds):
            # Полное окно и чуть случайности в выборе слов обычно разрывают круг
            log.info("Распознавание зациклилось, повторяю")
            text = _REPEAT.sub(r"\1", self._run(audio, language, self.FULL_CTX, temperature=0.4))
            # Круг из одних слов подсказки — это не речь, а шум
            if set(_words(text)) <= set(_words(self.prompt)):
                return ""
        return text

    def _run(
        self, audio, language, ctx: int, temperature: float = 0.0, sample_len: int | None = None
    ) -> str:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx_whisper.audio import HOP_LENGTH, log_mel_spectrogram, pad_or_trim
        from mlx_whisper.decoding import DecodingOptions, decode, detect_language

        samples = pad_or_trim(mx.array(audio), ctx * 2 * HOP_LENGTH)
        mel = log_mel_spectrogram(samples, n_mels=self._dims.n_mels)
        # Штатный энкодер принимает только 30 с, поэтому его шаги повторены с короткой позиционной
        # таблицей. Он же основная часть времени: считаем один раз на язык и на текст
        encoder = self._net.encoder
        features = nn.gelu(encoder.conv1(mel[None].astype(mx.float16)))
        features = nn.gelu(encoder.conv2(features))
        features = features + encoder._positional_embedding[: features.shape[1]]
        for block in encoder.blocks:
            features = block(features)[0]
        features = encoder.ln_post(features)
        # По этому размеру декодер отличает готовые признаки от спектрограммы
        self._net.dims = replace(self._dims, n_audio_ctx=ctx)
        if language is None:
            _, probs = detect_language(self._net, features)
            language = self._best_language(probs[0])
        options = DecodingOptions(
            language=language,
            prompt=self.prompt or None,
            without_timestamps=True,
            temperature=temperature,
            sample_len=sample_len,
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
