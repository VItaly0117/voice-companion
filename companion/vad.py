"""Silero VAD и нарезка потока на фразы."""

from collections import deque
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import numpy as np
import onnxruntime as ort

SAMPLE_RATE = 16_000
FRAME = 512  # размер окна, на котором обучен Silero
FRAME_SEC = FRAME / SAMPLE_RATE
CONTEXT = 64

PREROLL_FRAMES = 10  # ~0.3 с до срабатывания, иначе срезается первая согласная
START_FRAMES = 3
MIN_SPEECH_FRAMES = 8
SPECULATE_AFTER = 0.3
MAX_PHRASE_SEC = 28.0  # окно Whisper — 30 с


class SileroVad:
    """Потоковая обёртка: официальный пакет тянет torch, а веса ONNX уже есть в faster-whisper."""

    def __init__(self):
        # Пакет целиком не импортируем: ради одного файла он тянет ctranslate2 и PyAV
        package = Path(find_spec("faster_whisper").origin).parent
        path = package / "assets" / "silero_vad_v6.onnx"
        options = ort.SessionOptions()
        options.inter_op_num_threads = options.intra_op_num_threads = 1
        self._session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        window = np.concatenate([self._context, frame])[None, :]
        prob, self._h, self._c = self._session.run(
            None, {"input": window, "h": self._h, "c": self._c}
        )
        self._context = frame[-CONTEXT:]
        return float(prob.reshape(-1)[0])


@dataclass(frozen=True)
class PhraseEvent:
    """pause — короткая пауза, можно распознавать заранее; end — фраза закончена.

    Одинаковый key у pause и end значит, что между ними не было речи
    и заранее полученный текст остаётся верным.
    """

    kind: Literal["start", "pause", "end", "discard"]
    key: tuple[int, int] = (0, 0)
    audio: np.ndarray | None = None
    manual: bool = False


class Segmenter:
    def __init__(self, pause: float, threshold: float):
        self.pause = pause
        self._threshold = threshold
        self._vad = SileroVad()
        self._preroll: deque[np.ndarray] = deque(maxlen=PREROLL_FRAMES)
        self._phrase_id = 0
        self._ptt = False
        self._clear()

    def _clear(self) -> None:
        self._frames: list[np.ndarray] = []
        self._in_phrase = False
        self._onset = 0
        self._speech = 0
        self._silence = 0
        self._revision = 0

    def reset(self) -> None:
        self._clear()
        self._ptt = False
        self._preroll.clear()
        self._vad.reset()

    def _begin(self) -> PhraseEvent:
        self._phrase_id += 1
        self._in_phrase = True
        self._frames = list(self._preroll)
        self._speech = self._onset
        self._silence = 0
        return PhraseEvent("start")

    def _finish(self, manual: bool = False) -> PhraseEvent:
        enough = self._speech >= MIN_SPEECH_FRAMES
        event = PhraseEvent(
            "end" if enough else "discard",
            (self._phrase_id, self._revision),
            np.concatenate(self._frames) if enough else None,
            manual,
        )
        self._clear()
        self._preroll.clear()
        return event

    def press(self) -> list[PhraseEvent]:
        """Начало push-to-talk. Уже идущая фраза не теряется, а продолжается."""
        self._ptt = True
        return [] if self._in_phrase else [self._begin()]

    def release(self) -> list[PhraseEvent]:
        if not self._ptt:
            return []
        self._ptt = False
        return [self._finish(manual=True)] if self._in_phrase else []

    def feed(self, frame: np.ndarray) -> list[PhraseEvent]:
        prob = self._vad(frame)
        if not self._in_phrase:
            self._preroll.append(frame)
            self._onset = self._onset + 1 if prob >= self._threshold else 0
            return [self._begin()] if self._onset >= START_FRAMES else []

        self._frames.append(frame)
        # Гистерезис: тихие окончания слов не должны рвать фразу
        if prob >= self._threshold - (0.15 if self._silence == 0 else 0.0):
            if self._silence * FRAME_SEC >= SPECULATE_AFTER:
                self._revision += 1
            self._silence = 0
            self._speech += 1
        else:
            self._silence += 1

        if len(self._frames) * FRAME_SEC >= MAX_PHRASE_SEC:
            manual, self._ptt = self._ptt, False
            return [self._finish(manual)]
        if self._ptt:
            return []
        silence = self._silence * FRAME_SEC
        if silence >= self.pause:
            return [self._finish()]
        just_paused = silence >= SPECULATE_AFTER > silence - FRAME_SEC
        if just_paused and self._speech >= MIN_SPEECH_FRAMES:
            key = (self._phrase_id, self._revision)
            return [PhraseEvent("pause", key, np.concatenate(self._frames))]
        return []
