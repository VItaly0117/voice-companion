"""Распознавание речи: сменные бэкенды с общим интерфейсом и подсказкой словаря."""

import ctypes
import difflib
import io
import logging
import os
import re
import sys
import time
import wave
from abc import ABC, abstractmethod
from collections.abc import Callable
from pathlib import Path

import numpy as np

from companion.config import Settings
from companion.models import model_path
from companion.vad import SAMPLE_RATE

log = logging.getLogger(__name__)

# Whisper видит только 224 токена подсказки; кириллица — это примерно 2 символа на токен
PROMPT_CHARS = 420
MAX_TOKENS = 200  # вместе с подсказкой помещается в 448 токенов Whisper
# Если видеокарта считает фразу дольше стольких секунд, в режиме auto работает Parakeet
SLOW_ENCODER = 4.0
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


def _spelling_key(word: str) -> str:
    """Одно имя в украинском и русском написании даёт один ключ: Гауса и Гаусса."""
    key = word.lower().translate(str.maketrans("іїєґэё", "иеегее"))
    return re.sub(r"(.)\1", r"\1", key)


def fix_names(text: str, vocab: list[str]) -> str:
    """Исправляет искажённые фамилии по словарю: Понтінга → Пойнтінга, Максела → Максвелла.

    Нужна Parakeet: ей нельзя подсказать словарь заранее. Остальные слова не трогает: у них слишком
    много похожих форм.
    """
    names = {
        _spelling_key(word): word
        for term in vocab
        for word in re.findall(r"\w+", term)
        if len(word) > 4 and word[0].isupper() and not word.isupper()
    }

    def fix(match: re.Match) -> str:
        word = match[0]
        key = _spelling_key(word)
        # Одинаковая основа — это падеж, а не ошибка
        if len(word) < 5 or any(key[:-2] == name[: len(key) - 2] for name in names):
            return word
        same_length = [name for name in names if abs(len(name) - len(key)) < 2]
        similar = difflib.get_close_matches(key, same_length, n=1, cutoff=0.8)
        return names[similar[0]] if similar and similar[0][0] == key[0] else word

    return re.sub(r"\w+", fix, text)


class SpeechToText(ABC):
    label = ""  # как назвать модель в настройках
    note = ""  # почему выбрана не лучшая модель: это показывает проверка перед работой
    uses_language = True  # можно ли указать модели язык речи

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


def _is_hallucination(text: str, logprob: float, prompt: str) -> bool:
    """На шуме Whisper выдаёт куски подсказки. no_speech_prob у turbo всегда около нуля."""
    words = re.findall(r"\w+", text.lower())
    if logprob < -0.9 or (len(words) <= 1 and logprob < -0.35):
        return True
    # Последнее слово бывает оборвано. На внятной речи уверенность не падает ниже -0.3
    echo = " ".join(words[:-1]) in " ".join(re.findall(r"\w+", prompt.lower()))
    return echo and logprob < -0.5


_LOOP = re.compile(r"(.{2,60}?)\1{3,}.{0,60}$", re.DOTALL)
# Титры из обучающих видео: их Whisper пишет вместо шума, иногда с высокой уверенностью
_CREDITS = re.compile(
    r"\W*(дякую за увагу|спасибо за внимание|thanks for watching|"
    r"субтитр|редактор субтитр|продолжение следует|спасибо за просмотр|дякую за перегляд"
    r"|дякуємо за перегляд|продовження у? ?наступн|підписуйтесь на канал)",
    re.IGNORECASE,
)


def clean_noise(text: str) -> str:
    """Убирает то, что Whisper выдумывает на шуме: титры и повторы одного куска до предела."""
    if loop := _LOOP.search(text):
        # Всё начиная с повтора — сбой, а начало из нескольких слов могло быть настоящим
        text = text[: loop.start()].rstrip(" ,.")
        if len(text.split()) < 3:
            return ""
    return "" if _CREDITS.match(text) else text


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


def _video_memory() -> int:
    """Память самой большой видеокарты в байтах; у встроенной графики своей почти нет."""
    import winreg

    adapters = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    sizes = [0]
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, adapters) as root:
        for index in range(winreg.QueryInfoKey(root)[0]):
            try:
                with winreg.OpenKey(root, winreg.EnumKey(root, index)) as key:
                    sizes.append(winreg.QueryValueEx(key, "HardwareInformation.qwMemorySize")[0])
            except OSError:
                continue  # служебный раздел или карта без своей памяти
    return max(sizes)


class DirectMLEncoder:
    """Энкодер Whisper на любой видеокарте с DirectX 12: AMD, Intel или NVIDIA без CUDA.

    Энкодер занимает почти всё время распознавания. Декодер остаётся в CTranslate2 на процессоре.
    """

    REPO = "onnx-community/whisper-large-v3-turbo"
    FILE = "onnx/encoder_model_fp16.onnx"
    MIN_MEMORY = 3 * 1024**3  # сам энкодер занимает 1,3 ГБ, остальное нужно системе

    @classmethod
    def available(cls) -> bool:
        if sys.platform != "win32":
            return False
        import onnxruntime

        if "DmlExecutionProvider" not in onnxruntime.get_available_providers():
            return False
        return _video_memory() >= cls.MIN_MEMORY

    def __init__(self, on_progress: Callable[[int, int], None]):
        import onnxruntime

        path = model_path(self.REPO, [self.FILE], self.FILE, on_progress)
        options = onnxruntime.SessionOptions()
        options.enable_mem_pattern = False  # этого требует DirectML
        self._session = onnxruntime.InferenceSession(
            str(Path(path) / self.FILE), options, providers=["DmlExecutionProvider"]
        )

    def __call__(self, features: np.ndarray):
        import ctranslate2

        output = self._session.run(None, {"input_features": features[None].astype(np.float32)})[0]
        if not np.isfinite(output).all():
            raise RuntimeError("видеокарта вернула неверный результат")
        return ctranslate2.StorageView.from_array(output)


class Parakeet(SpeechToText):
    """NVIDIA Parakeet v3 на процессоре: 25 европейских языков, язык определяет сама.

    Whisper всегда считает 30 с звука, даже если фраза длится 2 с, а Parakeet — только саму фразу.
    Поэтому без видеокарты она быстрее в десятки раз, но чаще ошибается в терминах.
    """

    REPO = "istupakov/parakeet-tdt-0.6b-v3-onnx"
    label = "Parakeet на процесорі"
    uses_language = False
    _net = None

    def warmup(self, on_progress: Callable[[int, int], None]) -> None:
        import onnx_asr
        import onnxruntime

        files = ["config.json", "vocab.txt", "*.int8.onnx"]
        path = model_path(self.REPO, files, "encoder-model.int8.onnx", on_progress)
        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = max(2, (os.cpu_count() or 4) // 2)
        self._net = onnx_asr.load_model(
            "nemo-parakeet-tdt-0.6b-v3",
            path,
            quantization="int8",
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self._transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32), None)
        log.info("Parakeet: cpu")

    def _transcribe(self, audio, language):
        return fix_names(self._net.recognize(audio, sample_rate=SAMPLE_RATE), self.vocab)


class FasterWhisper(SpeechToText):
    _net = None
    _gpu: DirectMLEncoder | None = None

    def warmup(self, on_progress: Callable[[int, int], None]) -> None:
        from faster_whisper.utils import _MODELS

        files = ["*.json", "model.bin", "vocabulary.*"]
        repo = _MODELS.get(self.model, self.model)
        self._path = model_path(repo, files, "model.bin", on_progress)
        if _cuda_ready():
            try:
                self._load("cuda")
                return
            except (RuntimeError, ValueError):
                # Мало видеопамяти или слишком старая карта: на CPU медленнее, но работает
                log.exception("Модель не запустилась на видеокарте, считаю на CPU")
        elif self.model == DEFAULT_MODELS["faster_whisper"] and DirectMLEncoder.available():
            try:
                self._gpu = DirectMLEncoder(on_progress)
            except Exception:  # драйверы бросают что угодно, а процессор справится всегда
                log.exception("Энкодер не запустился на видеокарте, считаю на CPU")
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
        self._cpu_encode, self._net.encode = self._net.encode, self._encode
        self._encoded: tuple | None = None
        self._device = device
        # Нехватка памяти и библиотек видна только на первом проходе, а не при загрузке
        self._run(np.zeros(SAMPLE_RATE, dtype=np.float32), self.languages[0])
        log.info("Whisper %s: %s", self.model, "directml + cpu" if self._gpu else device)

    @property
    def label(self) -> str:
        on_gpu = self._gpu or self._device == "cuda"
        return "Whisper на відеокарті" if on_gpu else "Whisper на процесорі"

    def encode_seconds(self) -> float:
        """Сколько видеокарта считает одну фразу. Без видеокарты — бесконечность.

        Лучший из нескольких проходов: во время запуска карту могла занять другая программа.
        """
        best = float("inf")
        for _ in range(4):
            if not self._gpu and self._device != "cuda":
                return float("inf")
            self._encoded = None
            started = time.perf_counter()
            self._detect_language(np.zeros(SAMPLE_RATE, dtype=np.float32))
            best = min(best, time.perf_counter() - started)
            if best < SLOW_ENCODER:
                break
        return best

    def _encode(self, features: np.ndarray):
        """Один проход энкодера на окно: его результат нужен и для языка, и для текста."""
        if self._encoded and np.array_equal(self._encoded[0], features):
            return self._encoded[1]
        output = None
        if self._gpu:
            try:
                output = self._gpu(features)
            except Exception:  # драйвер перезапустился или не хватило видеопамяти
                log.exception("Видеокарта отказала, дальше считаю на CPU")
                self._gpu = None
        if output is None:
            output = self._cpu_encode(features)
        self._encoded = (features, output)
        return output

    def _detect_language(self, audio: np.ndarray) -> str:
        from faster_whisper.audio import pad_or_trim

        # Ровно то же окно, что возьмёт transcribe: тогда энкодер не запустится второй раз
        features = self._net.feature_extractor(audio)[:, :-1]
        window = pad_or_trim(features[:, : self._net.feature_extractor.nb_max_frames])
        probs = self._net.model.detect_language(self._encode(window))[0]
        return self._best_language({token[2:-2]: prob for token, prob in probs})

    def _transcribe(self, audio, language):
        return self._run(audio, language)

    def _run(self, audio, language):
        options = {
            "beam_size": 1,
            "temperature": 0.0,
            "condition_on_previous_text": False,
            "without_timestamps": True,
            "initial_prompt": self.prompt or None,
            # Зациклившись, модель писала бы до предела: лишние секунды и мусор на экране
            "max_new_tokens": min(MAX_TOKENS, 20 + int(len(audio) / SAMPLE_RATE * 12)),
        }
        language = language or self._detect_language(audio)
        text = self._decode(audio, language, options)
        if _LOOP.search(text) and options["initial_prompt"]:
            # На тихой речи модель зацикливается из-за самой подсказки, и от фразы остаётся
            # начало. Без подсказки она чаще дописывает до конца. Энкодер заново не считается
            text = self._decode(audio, language, {**options, "initial_prompt": None})
        return clean_noise(text)

    def _decode(self, audio, language, options) -> str:
        segments, _ = self._net.transcribe(audio, language=language, **options)
        return "".join(
            s.text for s in segments if not _is_hallucination(s.text, s.avg_logprob, self.prompt)
        )


class ApiWhisper(SpeechToText):
    def __init__(self, provider: str, api_key: str, **kwargs):
        super().__init__(**kwargs)
        from openai import OpenAI

        if not api_key:
            raise RuntimeError(f"Для STT_BACKEND={provider} потрібен {provider.upper()}_API_KEY")
        base_url = "https://api.groq.com/openai/v1" if provider == "groq" else None
        self.label = f"{self.model} ({provider})"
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


def load_stt(settings: Settings, on_progress: Callable[[int, int], None]) -> SpeechToText:
    """Готовая к работе модель. В режиме auto выбирает её под этот компьютер.

    Whisper точнее в терминах, но быстрый только на видеокарте. Без неё он считает фразу 8 с и
    дольше, поэтому там работает Parakeet.
    """
    if settings.stt_backend != "auto":
        stt = create_stt(settings, settings.stt_backend)
        stt.warmup(on_progress)
        return stt
    slow = 0.0
    # STT_MODEL задаёт модель Whisper: кто её вписал, хочет именно Whisper
    if settings.stt_model or DirectMLEncoder.available() or _cuda_ready():
        stt = create_stt(settings, "faster_whisper")
        stt.warmup(on_progress)
        if settings.stt_model:
            return stt
        seconds = stt.encode_seconds()
        if seconds < SLOW_ENCODER:
            return stt
        log.info("Видеокарта не подходит для Whisper: %.1f с на фразу", seconds)
        slow = seconds
    stt = create_stt(settings, "parakeet")
    stt.warmup(on_progress)
    if slow:
        stt.note = f"відеокарта зараз рахує фразу {slow:.0f} с: слабка або зайнята"
    return stt


def create_stt(settings: Settings, backend: str) -> SpeechToText:
    common = {
        "model": settings.stt_model or DEFAULT_MODELS.get(backend, ""),
        "languages": settings.stt_languages,
        "vocab": load_vocab(settings.vocab_path),
    }
    if backend == "parakeet":
        return Parakeet(**common)
    if backend == "faster_whisper":
        return FasterWhisper(**common)
    key = settings.groq_api_key if backend == "groq" else settings.openai_api_key
    return ApiWhisper(backend, key, **common)
