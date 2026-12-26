"""Настройки: .env задаёт дефолты, .local/settings.json хранит то, что переключено в UI."""

import hashlib
import json
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

FROZEN = getattr(sys, "frozen", False)  # собрано PyInstaller
if FROZEN:
    # Папку программы перезаписывает обновление, поэтому всё изменяемое живёт в профиле
    BUNDLE = Path(sys._MEIPASS)
    ROOT = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "Voice Companion"
    STATE_DIR = ROOT
else:
    BUNDLE = ROOT = Path(__file__).resolve().parent.parent
    STATE_DIR = ROOT / ".local"
DATA_DIR = Path("data")
UI_DIR = BUNDLE / "ui"
STATE_FILE = STATE_DIR / "settings.json"

# Отпечатки баз из прошлых установщиков. Без base.sha256 только по ним видно, что базу не правили:
# 0.1.0 и 0.2.0 его не записывали вовсе, 0.3.0 и 0.4.0 — если база уже совпадала с их собственной
OLD_BASES = {
    "f301d1a4bbaaee055b897d493d02d784950cbc339397e0819f8ca6eb7cb5be59",
    "781ee49a9dbe0cd5db32cb4f4f17e065cd27ca729320f73a40faa1dda6193fc3",
    "dcbf15ee5c20c63edc7c8648dc892d1a94b4864de71625b5ba49873f00296bf3",
    "85f66f6cad035f2c4fe763c933f8a37e8e6ac8bff1b4aa8ea461bb6c5573ea56",
}

# Поля, которые можно менять из интерфейса на лету
RUNTIME_FIELDS = (
    "audio_device",
    "mic_boost",
    "vad_pause",
    "stt_backend",
    "stt_language",
    "answer_on",
    "llm_mode",
    "llm_provider",
    "on_top",
)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        extra="ignore", env_ignore_empty=True, validate_assignment=True
    )

    llm_provider: Literal["anthropic", "openai", "gemini", "ollama", "none"] = "anthropic"
    llm_model: str = ""
    llm_mode: Literal["fallback", "parallel"] = "fallback"
    llm_reasoning_effort: str = ""
    llm_max_tokens: int = Field(3000, ge=256)
    openai_api_key: str = ""
    gemini_api_key: str = ""
    groq_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434/v1"

    stt_backend: Literal["auto", "faster_whisper", "parakeet", "groq", "openai"] = "auto"
    stt_model: str = ""
    stt_languages: Annotated[list[str], NoDecode] = ["uk", "ru"]
    stt_language: str = "auto"

    audio_device: str = ""
    mic_boost: bool = True
    vad_pause: float = Field(0.8, ge=0.4, le=3.0)
    vad_threshold: float = Field(0.5, gt=0, lt=1)
    answer_on: Literal["questions", "all"] = "questions"

    cards_path: Path = DATA_DIR / "cards.json"
    topics_path: Path = DATA_DIR / "topics.json"
    knowledge_path: Path = DATA_DIR / "knowledge_core.md"
    system_prompt_path: Path = DATA_DIR / "system_prompt.txt"
    local_prompt_path: Path = DATA_DIR / "system_prompt_local.txt"
    vocab_path: Path = DATA_DIR / "vocab.txt"

    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    card_threshold: float = Field(0.66, gt=0, le=1)
    port: int = 8790
    on_top: bool = False

    @field_validator("stt_languages", mode="before")
    @classmethod
    def _split_languages(cls, value):
        if isinstance(value, str):
            value = [part.strip() for part in value.split(",") if part.strip()]
        if not value:
            raise ValueError("STT_LANGUAGES не может быть пустым")
        return value

    @field_validator(
        "cards_path",
        "topics_path",
        "knowledge_path",
        "system_prompt_path",
        "local_prompt_path",
        "vocab_path",
    )
    @classmethod
    def _resolve(cls, value: Path) -> Path:
        value = value.expanduser()
        return value if value.is_absolute() else ROOT / value

    def runtime(self) -> dict:
        return {name: getattr(self, name) for name in RUNTIME_FIELDS}

    def update_runtime(self, changes: dict) -> set[str]:
        """Применяет изменения из UI, сохраняет их и возвращает имена изменившихся полей."""
        changed = set()
        for name, value in changes.items():
            if name in RUNTIME_FIELDS and getattr(self, name) != value:
                setattr(self, name, value)
                changed.add(name)
        if changed:
            STATE_DIR.mkdir(parents=True, exist_ok=True)
            # Без encoding Windows пишет в ANSI и портит кириллицу в именах устройств
            STATE_FILE.write_text(
                json.dumps(self.runtime(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
        return changed


def base_hash(folder: Path) -> str:
    """Отпечаток базы: меняется от любой правки, но не от вида переносов строк."""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.rglob("*") if p.is_file()):
        content = path.read_bytes().replace(b"\r\n", b"\n")
        digest.update(f"{path.relative_to(folder).as_posix()}\0{len(content)}\0".encode())
        digest.update(content)
    return digest.hexdigest()


def seed_base(bundled: Path, target: Path, stamp: Path) -> None:
    """Кладёт базу из установщика. Прежнюю заменяет, только если её никто не правил."""
    if target.exists():
        current = base_hash(target)
        if current == base_hash(bundled):
            stamp.write_text(current)  # иначе следующее обновление примет эту базу за правленую
            return
        shipped = {*OLD_BASES, stamp.read_text().strip() if stamp.exists() else ""}
        if current not in shipped:
            return
    # Сначала копия рядом: если программу прервут, половина базы не останется
    fresh = target.with_name(target.name + ".new")
    shutil.rmtree(fresh, ignore_errors=True)
    shutil.copytree(bundled, fresh)
    if target.exists():
        shutil.rmtree(target)
    fresh.rename(target)
    stamp.write_text(base_hash(target))


def upgrade_env(path: Path) -> None:
    """Порог из прежнего шаблона .env перебил бы новый, а под новый поиск он слишком низкий."""
    text = path.read_bytes()
    fresh = re.sub(rb"(?m)^CARD_THRESHOLD=0\.62(?=\r?$)", b"# CARD_THRESHOLD=0.66", text)
    if fresh != text:
        path.write_bytes(fresh)


def seed_user_files() -> None:
    """Готовит .env и базу там, где их можно править: при первом запуске и после обновления."""
    ROOT.mkdir(parents=True, exist_ok=True)
    if not (ROOT / ".env").exists():
        shutil.copyfile(BUNDLE / ".env.example", ROOT / ".env")
    upgrade_env(ROOT / ".env")
    try:
        seed_base(BUNDLE / DATA_DIR, ROOT / DATA_DIR, ROOT / "base.sha256")
    except OSError as error:
        # Файл базы открыт в другой программе: лучше запуститься со старой, чем не запуститься
        if not (ROOT / DATA_DIR).exists():
            raise
        print(f"База не обновлена: {error}")


def load_settings() -> Settings:
    if FROZEN:
        seed_user_files()
    # Через окружение, а не env_file: ключи должны увидеть и сами SDK
    load_dotenv(ROOT / ".env")
    settings = Settings()
    if STATE_FILE.exists():
        try:
            saved = json.loads(STATE_FILE.read_text(encoding="utf-8"))
            for name in RUNTIME_FIELDS:
                if name in saved:
                    setattr(settings, name, saved[name])
        except ValueError as error:
            print(f"Игнорирую повреждённый {STATE_FILE}: {error}")
    return settings
