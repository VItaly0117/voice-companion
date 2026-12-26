"""Потоковый ответ LLM. Ollama и Anthropic — родные протоколы, остальные говорят на OpenAI.

SDK подключаются при первом обращении: вместе они добавляли к запуску программы больше секунды.
"""

import asyncio
import json
import logging
import os
import re
import shutil
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Sequence
from pathlib import Path

import httpx2

from companion.config import Settings
from companion.retriever import Card, Chunk

log = logging.getLogger(__name__)

DEFAULT_MODELS = {
    "anthropic": "claude-haiku-5-5",
    "openai": "gpt-6-luna",
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "gemma3:4b",
}
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Контракт с ui/render.js. Живёт в коде, чтобы замена system_prompt.txt не ломала интерфейс
OUTPUT_FORMAT = """
Поверни відповідь строго в такому форматі, без тексту до і після нього. Маркери не перекладай:

[[SAY]]
Чітке означення та фізична суть академічною мовою, як на усному іспиті професору.
[[FORMULAS]]
$$формула в LaTeX$$
[[SYMBOLS]]
- $символ$ — точна назва величини, одиниця вимірювання (СІ)
[[USE]]
- фізичний зміст, межі застосовності або окремий випадок
[[NEXT]]
- назва пов'язаної теми

SAY — 2–3 точні, змістовні речення без формул і без побутових аналогій: лише те, що є в
конспекті або в чому ти точно впевнений. FORMULAS — 1–2 головні формули, кожна у своїй парі $$
на окремому рядку; якщо формули не потрібні, залиш FORMULAS і SYMBOLS порожніми. SYMBOLS —
кожна величина з формул окремим пунктом. USE — 2 пункти до 14 слів кожен. NEXT — 2–3 теми.
""".strip()

# Локальная модель читает ~300 токенов в секунду и пишет 10–30, поэтому здесь всё коротко
LOCAL_FORMAT = """
Формат відповіді, без тексту поза ним:

[[SAY]]
2–3 речення: означення і фізична суть, без формул.
[[FORMULAS]]
$$головна формула$$
[[SYMBOLS]]
- $символ$ — величина, одиниця СІ
[[USE]]
- коли застосовується, одним реченням
""".strip()


class LlmError(Exception):
    """Ошибка с текстом, который можно показать пользователю."""


def language_order(question: str) -> str:
    """Маленькие модели сбиваются на язык конспекта. Приказ на нужном языке действует лучше."""
    text = question.lower()
    # Русский узнаём по буквам и служебным словам, всё остальное считаем украинским
    if not re.search(r"[іїєґ]", text) and re.search(
        r"[ыэъё]|\b(что|как|какой|какая|какое|какие|зачем|почему|чему|равна|равен|где|когда|найти)\b",
        text,
    ):
        return "Отвечай на русском языке, даже если конспект на украинском."
    if not re.search(r"[а-яіїєґ]", text):
        return "Answer in English."
    return "Відповідай українською мовою."


def build_system(role: str, question: str, compact: bool = False) -> str:
    output = LOCAL_FORMAT if compact else OUTPUT_FORMAT
    return f"{language_order(question)}\n\n{role.strip()}\n\n{output}"


def _card_note(card: Card, limit: int) -> str:
    text = " ".join([card.say, *card.bullets])[:limit]
    formula = f" $${card.formulas[0]}$$" if card.formulas else ""
    return f"- {card.title} {text}{formula}"


def _format_history(history: list[tuple[str, str]] | None) -> str:
    if not history:
        return ""
    items = []
    for q, a in history:
        short_a = re.sub(r"\s+", " ", a).strip()[:260]
        items.append(f"П: {q}\nВ: {short_a}" if short_a else f"П: {q}")
    return "<previous>\n" + "\n---\n".join(items) + "\n</previous>\n\n"


def build_prompt(
    question: str,
    chunks: list[Chunk],
    history: list[tuple[str, str]] | None = None,
    cards: Sequence[Card] = (),
    compact: bool = False,
) -> str:
    # Готовые ответы из базы на соседние вопросы держат модель ближе к курсу, чем один конспект
    notes = [_card_note(card, 220 if compact else 500) for card in cards]
    notes += [f"### {c.heading}\n{c.text[:700] if compact else c.text}" for c in chunks]
    context = "\n\n".join(notes) or "(нічого не знайдено)"
    prev = _format_history(history[-1:] if compact and history else history)
    sections = "[[SAY]], [[FORMULAS]], [[SYMBOLS]], [[USE]]" + ("" if compact else ", [[NEXT]]")
    return (
        f"{prev}<notes>\n{context}\n</notes>\n\n<question>\n{question}\n</question>\n\n"
        f"Формат: {sections}. " + language_order(question)
    )


class LlmClient(ABC):
    def __init__(self, settings: Settings):
        self.provider = settings.llm_provider
        self.model = settings.llm_model or DEFAULT_MODELS[self.provider]
        self._max_tokens = settings.llm_max_tokens
        self._effort = settings.llm_reasoning_effort

    @abstractmethod
    def stream(self, system: str, prompt: str) -> AsyncIterator[str]: ...


class AnthropicClient(LlmClient):
    def __init__(self, settings: Settings):
        super().__init__(settings)
        import anthropic

        # Без аргументов: SDK сам найдёт ANTHROPIC_API_KEY или вход через `ant auth login`
        self._client = anthropic.AsyncAnthropic(timeout=30, max_retries=1)

    async def stream(self, system, prompt):
        import anthropic

        try:
            async with self._client.messages.stream(
                model=self.model,
                max_tokens=self._max_tokens,
                system=system,
                messages=[{"role": "user", "content": prompt}],
                output_config={"effort": self._effort or "low"},
            ) as stream:
                async for text in stream.text_stream:
                    yield text
                message = await stream.get_final_message()
            if message.stop_reason == "refusal":
                raise LlmError("Модель відмовилася відповідати на це питання")
        except anthropic.AuthenticationError as error:
            raise LlmError("Anthropic не прийняв ключ: перевір ANTHROPIC_API_KEY") from error
        except anthropic.RateLimitError as error:
            raise LlmError("Anthropic: перевищено ліміт запитів") from error
        except anthropic.APIStatusError as error:
            raise LlmError(f"Anthropic {error.status_code}: {error.message}") from error
        except anthropic.APIConnectionError as error:
            raise LlmError("Немає зв'язку з Anthropic") from error
        except (anthropic.AnthropicError, TypeError) as error:
            # Так SDK сообщает, что не нашёл вообще никаких учётных данных
            raise LlmError("Немає доступу до Anthropic: додай ANTHROPIC_API_KEY у .env") from error


class OpenAiCompatibleClient(LlmClient):
    def __init__(self, settings: Settings):
        super().__init__(settings)
        import openai

        key, url = {
            "openai": (settings.openai_api_key, None),
            "gemini": (settings.gemini_api_key, GEMINI_URL),
        }[self.provider]
        if not key:
            raise LlmError(f"Додай {self.provider.upper()}_API_KEY у .env")
        self._client = openai.AsyncOpenAI(api_key=key, base_url=url, timeout=30, max_retries=1)

    async def stream(self, system, prompt):
        import openai

        options = {}
        effort = self._effort or ("none" if self.provider == "openai" else "")
        if effort:
            options["reasoning_effort"] = effort
        limit = "max_completion_tokens" if self.provider == "openai" else "max_tokens"
        options[limit] = self._max_tokens
        try:
            stream = await self._client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                stream=True,
                **options,
            )
            async with stream:
                async for event in stream:
                    if event.choices and event.choices[0].delta.content:
                        yield event.choices[0].delta.content
        except openai.AuthenticationError as error:
            raise LlmError(f"{self.provider}: ключ не прийнято") from error
        except openai.NotFoundError as error:
            raise LlmError(f"Модель {self.model} не знайдено") from error
        except openai.RateLimitError as error:
            raise LlmError(f"{self.provider}: перевищено ліміт запитів") from error
        except openai.APIStatusError as error:
            raise LlmError(f"{self.provider} {error.status_code}: {error.message}") from error
        except openai.APIConnectionError as error:
            raise LlmError(f"Немає зв'язку з {self.provider}") from error


# Из Finder программе достаётся короткий PATH, без Homebrew
OLLAMA_PATHS = ("/opt/homebrew/bin/ollama", "/usr/local/bin/ollama")


def _ollama_binary() -> str | None:
    return shutil.which("ollama") or next((p for p in OLLAMA_PATHS if Path(p).exists()), None)


class OllamaClient(LlmClient):
    """Родной протокол Ollama: только в нём задаются память под контекст и время жизни модели."""

    server: asyncio.subprocess.Process | None = None  # запущенный нами, гасим при выходе
    CONTEXT = 3072
    ANSWER_TOKENS = 500

    def __init__(self, settings: Settings):
        super().__init__(settings)
        self._url = settings.ollama_base_url.rstrip("/").removesuffix("/v1")

    async def stream(self, system, prompt):
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt},
            ],
            # Пока модель в памяти, следующий ответ начинается на несколько секунд раньше
            "keep_alive": "10m",
            "options": {
                "temperature": 0.2,  # на обычной температуре gemma3:4b ломает формат
                "num_ctx": self.CONTEXT,
                "num_predict": min(self._max_tokens, self.ANSWER_TOKENS),
            },
        }
        try:
            async for token in self._chat(body):
                yield token
        except httpx2.ConnectError:
            await self._start_server()
            try:
                async for token in self._chat(body):
                    yield token
            except httpx2.HTTPError as error:
                raise LlmError("Немає зв'язку з Ollama") from error
        except httpx2.HTTPError as error:
            raise LlmError(f"Ollama не відповідає: {error or type(error).__name__}") from error

    async def _chat(self, body: dict) -> AsyncIterator[str]:
        # Долго ждём только первый ответ: в это время веса читаются с диска
        timeout = httpx2.Timeout(180, connect=3)
        async with httpx2.AsyncClient(timeout=timeout, trust_env=False) as client:
            async with client.stream("POST", f"{self._url}/api/chat", json=body) as response:
                if response.status_code == 404:
                    raise LlmError(
                        f"Модель {self.model} не знайдено. Виконай ollama pull {self.model}"
                    )
                if response.status_code != 200:
                    detail = (await response.aread()).decode(errors="replace")[:200]
                    raise LlmError(f"Ollama {response.status_code}: {detail}")
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        raise LlmError(f"Ollama: {event['error']}")
                    if token := event.get("message", {}).get("content"):
                        yield token

    async def _start_server(self) -> None:
        """Сервер Ollama не запущен: поднимаем сами, чтобы не просить об этом человека."""
        local = re.match(r"https?://(localhost|127\.0\.0\.1)(:\d+)?$", self._url)
        binary = _ollama_binary()
        if not local or not binary:
            raise LlmError("Немає зв'язку з Ollama. Запусти ollama serve")
        log.info("Запускаю ollama serve")
        OllamaClient.server = await asyncio.create_subprocess_exec(
            binary,
            "serve",
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            env={**os.environ, "OLLAMA_HOST": self._url.split("//")[1]},
        )
        async with httpx2.AsyncClient(timeout=1, trust_env=False) as client:
            for _ in range(50):
                await asyncio.sleep(0.2)
                try:
                    await client.get(f"{self._url}/api/version")
                    return
                except httpx2.HTTPError:
                    pass
        raise LlmError("Ollama не запустилась")


def stop_local_server() -> None:
    server = OllamaClient.server
    if server and server.returncode is None:
        server.terminate()


def create_llm(settings: Settings) -> LlmClient | None:
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "anthropic":
        return AnthropicClient(settings)
    if settings.llm_provider == "ollama":
        return OllamaClient(settings)
    return OpenAiCompatibleClient(settings)
