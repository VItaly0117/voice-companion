"""FastAPI: отдаёт UI и держит WebSocket с событиями ассистента."""

import asyncio
import json
import logging
import mimetypes
from contextlib import asynccontextmanager

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from companion.assistant import Assistant
from companion.config import UI_DIR, Settings

log = logging.getLogger(__name__)

# Windows берёт типы из реестра, где .js бывает text/plain, и браузер отказывается запускать модули
mimetypes.add_type("text/javascript", ".js")
mimetypes.add_type("text/css", ".css")


def create_app(settings: Settings) -> FastAPI:
    clients: set[asyncio.Queue] = set()

    def emit(event: dict) -> None:
        # Сериализуем сразу: запись истории мутирует, пока сообщение ждёт отправки
        message = json.dumps(event, ensure_ascii=False)
        for queue in clients:
            queue.put_nowait(message)

    assistant = Assistant(settings, emit)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        startup = asyncio.create_task(assistant.start())
        yield
        startup.cancel()
        await asyncio.gather(startup, return_exceptions=True)
        await assistant.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    origins = {f"http://{host}:{settings.port}" for host in ("127.0.0.1", "localhost")}

    async def dispatch(message: dict) -> None:
        match message:
            case {"type": "ask", "text": str(text)}:
                assistant.ask(text)
            case {"type": "expand", "id": int(entry_id)}:
                assistant.expand(entry_id)
            case {"type": "listen", "on": bool(on)}:
                await assistant.listen(on)
            case {"type": "ptt", "down": bool(down)}:
                await assistant.push_to_talk(down)
            case {"type": "settings", "changes": dict(changes)}:
                await assistant.update_settings(changes)
            case {"type": "devices"}:
                await assistant.devices()
            case {"type": "fix", "action": str(action)}:
                if action == "use_ollama":
                    await assistant.update_settings({"llm_provider": "ollama"})
                else:
                    assistant.fix(action)
            case {"type": "load_models"}:
                assistant.retry_load()
            case {"type": "reload"}:
                await assistant.reload_knowledge()
            case _:
                log.warning("Неизвестное сообщение: %s", str(message)[:200])

    @app.websocket("/ws")
    async def websocket(ws: WebSocket) -> None:
        # CORS на WebSocket не действует: без проверки любой сайт мог бы слушать микрофон
        origin = ws.headers.get("origin")
        if origin is not None and origin not in origins:
            await ws.close(code=1008)
            return
        await ws.accept()
        queue: asyncio.Queue[str] = asyncio.Queue()
        queue.put_nowait(json.dumps(assistant.snapshot(), ensure_ascii=False))
        clients.add(queue)

        async def send() -> None:
            while True:
                await ws.send_text(await queue.get())

        sender = asyncio.create_task(send())
        try:
            while True:
                try:
                    message = json.loads(await ws.receive_text())
                    await dispatch(message)
                except (json.JSONDecodeError, ValidationError) as error:
                    log.warning("Некорректное сообщение: %s", error)
        except WebSocketDisconnect:
            pass
        finally:
            clients.discard(queue)
            sender.cancel()
            if not clients:
                # Окно закрыли с зажатым пробелом: иначе запись осталась бы включённой
                await assistant.push_to_talk(False)

    app.mount("/", StaticFiles(directory=UI_DIR, html=True), name="ui")
    return app
