"""Захват звука с любого входного устройства и приведение к кадрам 16 кГц моно."""

import ctypes
import sys
import threading
from collections.abc import Callable

import numpy as np
import sounddevice as sd
import soxr

from companion.vad import FRAME, SAMPLE_RATE

WINDOWS = sys.platform == "win32"
# Имя «Стерео микшер» Windows переводит на язык системы
VIRTUAL_MARKERS = (
    "blackhole", "loopback", "soundflower", "aggregate",
    "vb-audio", "vb-cable", "cable output", "voicemeeter",
    "stereo mix", "стерео микшер", "стереомикшер", "стерео мікшер", "стереомікшер",
)  # fmt: skip


def init_audio_thread() -> None:
    """WASAPI работает через COM, а его Windows требует включать в каждом потоке отдельно."""
    if WINDOWS:
        ctypes.windll.ole32.CoInitializeEx(None, 0)


def _host_api() -> int | None:
    """Windows показывает каждое устройство до четырёх раз, по разу на звуковой API.

    WASAPI — единственный из них, где имена не обрезаны до 31 символа и нет лишней задержки.
    """
    if WINDOWS:
        for index, api in enumerate(sd.query_hostapis()):
            if api["name"] == "Windows WASAPI" and api["default_input_device"] >= 0:
                return index
    return None


def _inputs() -> list[tuple[int, str]]:
    api = _host_api()
    return [
        (index, device["name"])
        for index, device in enumerate(sd.query_devices())
        if device["max_input_channels"] > 0 and (api is None or device["hostapi"] == api)
    ]


class AutoGain:
    """Подтягивает тихий голос (преподаватель в дальнем конце комнаты) до рабочей громкости.

    Только усиливает. Шумоподавления нет намеренно: на проверке оно ухудшало распознавание.
    """

    TARGET = 0.5  # пик после усиления
    MAX_GAIN = 12.0  # +21 дБ; дальше растёт уже в основном шум
    RELEASE = 0.5 ** (FRAME / SAMPLE_RATE / 3.0)  # пик забывается вдвое за 3 с

    def __init__(self):
        self._peak = self.TARGET

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        self._peak = max(float(np.abs(frame).max()), self._peak * self.RELEASE)
        gain = min(self.MAX_GAIN, max(1.0, self.TARGET / max(self._peak, 1e-6)))
        return np.clip(frame * gain, -1.0, 1.0) if gain > 1.0 else frame


class AudioCapture:
    def __init__(self, on_frame: Callable[[np.ndarray], None]):
        """on_frame вызывается из аудиопотока PortAudio, поэтому обязан быть быстрым."""
        self.boost = True
        self._on_frame = on_frame
        self._stream: sd.InputStream | None = None
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self._stream is not None and self._stream.active

    def devices(self) -> list[dict]:
        with self._lock:
            if self._stream is None:
                # PortAudio кэширует список; без переинициализации не видно подключённых позже
                sd._terminate()
                sd._initialize()
            return [
                {"name": name, "system": any(m in name.lower() for m in VIRTUAL_MARKERS)}
                for _, name in _inputs()
            ]

    def start(self, device_name: str) -> None:
        self.stop()
        with self._lock:
            # PortAudio помнит устройства с запуска: без этого новое по умолчанию не найдётся
            sd._terminate()
            sd._initialize()
            index = self._find(device_name)
            info = sd.query_devices(index, "input")
            rate = int(info["default_samplerate"])
            channels = min(2, info["max_input_channels"])
            resampler = soxr.ResampleStream(rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")
            pending = np.empty(0, dtype=np.float32)
            gain = AutoGain()

            def callback(data, _frames, _time, _status):
                nonlocal pending
                mono = data.mean(axis=1, dtype=np.float32)
                pending = np.concatenate([pending, resampler.resample_chunk(mono)])
                while len(pending) >= FRAME:
                    frame = pending[:FRAME].copy()
                    self._on_frame(gain(frame) if self.boost else frame)
                    pending = pending[FRAME:]

            stream = sd.InputStream(
                device=index,
                samplerate=rate,
                channels=channels,
                dtype="float32",
                blocksize=int(rate * 0.03),
                callback=callback,
                # Массивы из 4 микрофонов в ноутбуках иначе не отдают звук в стерео
                extra_settings=(
                    sd.WasapiSettings(auto_convert=True) if _host_api() is not None else None
                ),
            )
            try:
                stream.start()
            except Exception:
                stream.close()
                raise
            self._stream = stream

    def stop(self) -> None:
        with self._lock:
            if self._stream is not None:
                self._stream.close()
                self._stream = None

    @staticmethod
    def _find(name: str) -> int:
        if not name:
            api = _host_api()
            index = (
                sd.default.device[0]
                if api is None
                else sd.query_hostapis(api)["default_input_device"]
            )
            if index is None or index < 0:
                raise RuntimeError("У системі немає пристрою введення")
            return index
        for index, device_name in _inputs():
            if device_name == name:
                return index
        raise RuntimeError(f"Пристрій «{name}» не знайдено")
