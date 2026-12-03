from __future__ import annotations

import asyncio
import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from src.core.config import config
from src.core.pipeline import PipelineEvent, VoicePipeline
from src.services.sarvam import TTS_LANGUAGES

logger = logging.getLogger(__name__)

pipeline: VoicePipeline | None = None
pipeline_thread: threading.Thread | None = None
connected_clients: list[WebSocket] = []
_loop: asyncio.AbstractEventLoop | None = None
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_TEXT_CHARS = 2000
MAX_MESSAGE_CHARS = 16_000  # also enforced by uvicorn's ws_max_size when started from main.py
# Browsers always send Origin on WebSocket handshakes, so a foreign page can't hijack /ws.
# A missing Origin means a non-browser client (script, curl); those can already reach the
# localhost-only port directly, so allowing them adds no cross-site exposure.
ALLOWED_ORIGINS = {f"http://127.0.0.1:{config.port}", f"http://localhost:{config.port}"}
# A page on another site can point its own hostname at 127.0.0.1 (DNS rebinding) and read
# plain HTTP responses; rejecting foreign Host headers stops that.
ALLOWED_HOSTS = ["127.0.0.1", "localhost"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, pipeline_thread, _loop
    _loop = asyncio.get_running_loop()
    pipeline = VoicePipeline(config)

    chunks = await asyncio.to_thread(pipeline.load_knowledge)
    print(f"RAG knowledge loaded: {chunks} chunks")

    pipeline.add_listener(_broadcast_event_sync)
    pipeline.add_level_listener(_broadcast_event_sync)

    pipeline_thread = threading.Thread(target=pipeline.start, daemon=True)
    pipeline_thread.start()
    print("Voice pipeline started in background thread.")

    yield

    # Only signal: the pipeline thread does its own cleanup (mic, HTTP clients).
    pipeline.stop()
    await asyncio.to_thread(pipeline_thread.join, 5.0)
    print("Voice pipeline stopped.")


app = FastAPI(title="Voice AI Pipeline", lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=ALLOWED_HOSTS)


@app.middleware("http")
async def static_rules(request: Request, call_next):
    path = request.url.path
    # StaticFiles serves dotfiles (.ruff_cache, editor folders); nothing hidden is public.
    if any(part.startswith(".") for part in path.split("/")):
        return PlainTextResponse("Not Found", status_code=404)
    response = await call_next(request)
    if path.startswith("/static/") and "v" in request.query_params:
        # Versioned URLs (?v=N, bumped on every change) never change content.
        response.headers["Cache-Control"] = "public, max-age=31536000, immutable"
    else:
        response.headers["Cache-Control"] = "no-cache"
    return response


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def _frame(state: str, data: dict[str, object]) -> str:
    return json.dumps({"state": state, "data": data, "timestamp": 0})


def _state() -> str:
    return pipeline.state.value if pipeline else "idle"


def _broadcast_event_sync(event: PipelineEvent) -> None:
    """Bridge from sync pipeline thread to async WebSocket broadcast."""
    if not connected_clients or _loop is None or not _loop.is_running():
        return
    message = json.dumps({
        "state": event.state.value,
        "data": {k: _serialize(v) for k, v in event.data.items()},
        "timestamp": event.timestamp,
    })
    asyncio.run_coroutine_threadsafe(_broadcast(message), _loop)


def _serialize(value: object) -> object:
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


async def _broadcast(message: str) -> None:
    clients = list(connected_clients)
    results = await asyncio.gather(
        *(asyncio.wait_for(ws.send_text(message), timeout=2.0) for ws in clients),
        return_exceptions=True,
    )
    for ws, result in zip(clients, results):
        if isinstance(result, Exception) and ws in connected_clients:
            # Close it too: a tab left open but never sent to again would freeze on its
            # last state; closing makes the page reconnect and resync.
            connected_clients.remove(ws)
            try:
                await asyncio.wait_for(ws.close(code=1011), timeout=1.0)
            except Exception:
                pass


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    origin = websocket.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    connected_clients.append(websocket)

    async def reply(data: dict[str, object]) -> None:
        await websocket.send_text(_frame(_state(), data))

    try:
        # Everything the page needs on (re)connect, in one frame.
        hello: dict[str, object] = {
            "info": "hello",
            "muted": pipeline.muted if pipeline else False,
            "voice_language": (pipeline.voice_language if pipeline else None) or "auto",
        }
        if pipeline and pipeline.mic_error:
            hello["error"] = pipeline.mic_error  # emitted before this tab connected
        await reply(hello)

        while True:
            try:
                raw = await websocket.receive_text()
            except (KeyError, TypeError):  # binary frame
                continue
            if len(raw) > MAX_MESSAGE_CHARS:
                continue
            try:
                msg = json.loads(raw)
            except (ValueError, RecursionError):  # bad or absurdly nested JSON
                continue
            if not isinstance(msg, dict) or pipeline is None:
                continue
            action = msg.get("action")

            if action == "reset":
                pipeline.reset_conversation()
                await reply({"info": "conversation_reset"})
                await asyncio.to_thread(pipeline.stop_audio)

            elif action in ("mute", "unmute"):
                if action == "mute":
                    pipeline.mute()
                else:
                    pipeline.unmute()
                # Every tab shows the same mic state.
                await _broadcast(_frame(_state(), {"info": action + "d"}))

            elif action == "send_text":
                text = msg.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                if len(text) > MAX_TEXT_CHARS:
                    await reply({"error": f"Message too long (max {MAX_TEXT_CHARS} characters)."})
                elif not pipeline.submit_text(text.strip()):
                    # One turn at a time; rejected, not queued. The text says which message it was.
                    await reply({"info": "busy", "text": text.strip()})

            elif action == "set_language":
                # "auto" = reply in the language the user spoke
                choice = msg.get("language")
                if isinstance(choice, str) and (choice == "auto" or choice in TTS_LANGUAGES):
                    pipeline.set_voice_language(None if choice == "auto" else choice)
                    # One setting for the whole server, so every tab shows it.
                    await _broadcast(_frame(_state(), {"voice_language": pipeline.voice_language or "auto"}))
                else:
                    await reply({"voice_language": pipeline.voice_language or "auto"})

            elif action == "interrupt":
                # Cancel here, before another tab can start a turn, so Stop hits the turn the
                # user saw. The pipeline broadcasts LISTENING (info: interrupted) itself.
                # Stopping the sound device can block for a moment, so that runs off the loop.
                pipeline.cancel_turn()
                await asyncio.to_thread(pipeline.stop_audio)
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in connected_clients:
            connected_clients.remove(websocket)


@app.get("/", response_class=FileResponse)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
async def health() -> dict[str, object]:
    mic_error = pipeline.mic_error if pipeline else None
    return {
        "status": "degraded" if mic_error else "ok",
        "microphone": mic_error or "ok",
        "pipeline_state": pipeline.state.value if pipeline else "not_started",
        "muted": pipeline.muted if pipeline else False,
        "voice_language": (pipeline.voice_language if pipeline else None) or "auto",
    }
