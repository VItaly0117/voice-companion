"""Локальные модели: скачивание Whisper с прогрессом и починка кэша Hugging Face."""

import logging
import os
from collections.abc import Callable
from pathlib import Path

from faster_whisper.utils import _MODELS
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from tqdm import tqdm

from companion.config import STATE_DIR

log = logging.getLogger(__name__)

MODELS_DIR = STATE_DIR / "models"
_FILES = ["config.json", "preprocessor_config.json", "model.bin", "tokenizer.json", "vocabulary.*"]


def replace_links() -> None:
    """Меняет символические ссылки в кэше на сами файлы.

    Inno Setup запрещает переходить по ссылкам себе и всем, кого запускает (WinError 448), поэтому
    сразу после установки программа не видела уже скачанных моделей. Новые ссылки не появляются
    из-за HF_HUB_DISABLE_SYMLINKS в __init__.py, а эти остались от прежних запусков.
    """
    for link in [path for path in MODELS_DIR.rglob("*") if path.is_symlink()]:
        blob = Path(os.path.normpath(link.parent / os.readlink(link)))
        link.unlink()
        if blob.is_file():
            os.replace(blob, link)


def whisper_path(model: str, on_progress: Callable[[int, int], None]) -> str:
    """Папка с моделью. Если её нет на диске, скачивает и сообщает: скачано байт, всего байт."""
    if os.path.isdir(model):
        return model
    options = {
        "repo_id": _MODELS.get(model, model),
        "allow_patterns": _FILES,
        "cache_dir": str(MODELS_DIR),
    }
    try:
        path = snapshot_download(**options, local_files_only=True)
        if (Path(path) / "model.bin").is_file():
            return path
    except LocalEntryNotFoundError:
        pass

    class Progress(tqdm):
        def __init__(self, *args, **kwargs):
            # Полос несколько: по сети, по записи на диск и по числу файлов. Нужна запись на диск
            self._on_disk = str(kwargs.get("desc", "")).startswith("Reconstructing")
            super().__init__(*args, **{**kwargs, "disable": True})

        def update(self, n=1):
            if self._on_disk and n:
                self.n += n
                on_progress(int(self.n), int(self.total or 0))

    log.info("Скачиваю модель %s", options["repo_id"])
    try:
        return snapshot_download(**options, tqdm_class=Progress)
    except LocalEntryNotFoundError as error:
        raise RuntimeError("модель не завантажено, перевір інтернет") from error
