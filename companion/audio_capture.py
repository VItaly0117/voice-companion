"""Захват звука с любого входного устройства и приведение к кадрам 16 кГц моно."""

import threading
from collections.abc import Callable

import numpy as np
import sounddevice as sd
import soxr

from companion.vad import FRAME, SAMPLE_RATE

VIRTUAL_MARKERS = ("blackhole", "loopback", "soundflower", "aggregate", "vb-cable")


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
                {
                    "name": device["name"],
                    "system": any(m in device["name"].lower() for m in VIRTUAL_MARKERS),
                }
                for device in sd.query_devices()
                if device["max_input_channels"] > 0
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
            index = sd.default.device[0]
            if index is None or index < 0:
                raise RuntimeError("У системі немає пристрою введення")
            return index
        for index, device in enumerate(sd.query_devices()):
            if device["name"] == name and device["max_input_channels"] > 0:
                return index
        raise RuntimeError(f"Пристрій «{name}» не знайдено")
