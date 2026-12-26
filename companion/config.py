"""Настройки: .env задаёт дефолты, .local/settings.json хранит то, что переключено в UI."""

import json
import platform
import sys
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent
UI_DIR = ROOT / "ui"
STATE_DIR = ROOT / ".local"
STATE_FILE = STATE_DIR / "settings.json"
APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"

# Поля, которые можно менять из интерфейса на лету
RUNTIME_FIELDS = (
    "audio_device",
    "mic_boost",
    "vad_pause",
    "stt_language",
    "answer_on",
    "llm_mode",
    "llm_provider",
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

    stt_backend: Literal["mlx", "faster_whisper", "groq", "openai"] = (
        "mlx" if APPLE_SILICON else "faster_whisper"
    )
    stt_model: str = ""
    stt_languages: Annotated[list[str], NoDecode] = ["uk", "ru"]
    stt_language: str = "auto"

    audio_device: str = ""
    mic_boost: bool = True
    vad_pause: float = Field(0.8, ge=0.4, le=3.0)
    vad_threshold: float = Field(0.5, gt=0, lt=1)
    answer_on: Literal["questions", "all"] = "questions"

    cards_path: Path = Path("data/cards.json")
    topics_path: Path = Path("data/topics.json")
    knowledge_path: Path = Path("data/knowledge_core.md")
    system_prompt_path: Path = Path("data/system_prompt.txt")
    local_prompt_path: Path = Path("data/system_prompt_local.txt")
    vocab_path: Path = Path("data/vocab.txt")

    embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    card_threshold: float = Field(0.66, gt=0, le=1)
    port: int = 8790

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
            STATE_DIR.mkdir(exist_ok=True)
            STATE_FILE.write_text(json.dumps(self.runtime(), ensure_ascii=False, indent=2))
        return changed


def load_settings() -> Settings:
    # Через окружение, а не env_file: ключи должны увидеть и сами SDK
    load_dotenv(ROOT / ".env")
    settings = Settings()
    if STATE_FILE.exists():
        try:
            saved = json.loads(STATE_FILE.read_text())
            for name in RUNTIME_FIELDS:
                if name in saved:
                    setattr(settings, name, saved[name])
        except ValueError as error:
            print(f"Игнорирую повреждённый {STATE_FILE}: {error}")
    return settings
