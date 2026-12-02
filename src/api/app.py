from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.core.config import config
from src.core.pipeline import PipelineEvent, PipelineState, VoicePipeline
from src.services.sarvam import TTS_LANGUAGES


pipeline: VoicePipeline | None = None
pipeline_thread: threading.Thread | None = None
connected_clients: list[WebSocket] = []
STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_TEXT_CHARS = 2000
# Browsers always send Origin on WebSocket handshakes, so a foreign page can't hijack /ws.
# A missing Origin means a non-browser client (script, curl); those can already reach the
# localhost-only port directly, so allowing them adds no cross-site exposure.
ALLOWED_ORIGINS = {f"http://127.0.0.1:{config.port}", f"http://localhost:{config.port}"}


@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline, pipeline_thread
    pipeline = VoicePipeline(config)

    chunks = pipeline.load_knowledge()
    print(f"RAG knowledge loaded: {chunks} chunks")

    pipeline.add_listener(_broadcast_event_sync)

    pipeline_thread = threading.Thread(target=pipeline.start, daemon=True)
    pipeline_thread.start()
    print("Voice pipeline started in background thread.")

    yield

    # Only signal: the pipeline thread does its own cleanup (mic, HTTP clients).
    if pipeline:
        pipeline.stop()
    if pipeline_thread:
        await asyncio.to_thread(pipeline_thread.join, 5.0)
    print("Voice pipeline stopped.")


app = FastAPI(title="Voice AI Pipeline", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

_loop: asyncio.AbstractEventLoop | None = None


def _broadcast_event_sync(event: PipelineEvent) -> None:
    """Bridge from sync pipeline thread to async WebSocket broadcast."""
    global _loop
    if not connected_clients:
        return

    message = json.dumps({
        "state": event.state.value,
        "data": {k: _serialize(v) for k, v in event.data.items()},
        "timestamp": event.timestamp,
    })

    if _loop is not None and _loop.is_running():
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
            connected_clients.remove(ws)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    global _loop
    origin = websocket.headers.get("origin")
    if origin is not None and origin not in ALLOWED_ORIGINS:
        await websocket.close(code=1008)
        return
    await websocket.accept()
    connected_clients.append(websocket)
    _loop = asyncio.get_event_loop()

    try:
        # Send current state
        if pipeline:
            await websocket.send_text(json.dumps({
                "state": pipeline.state.value,
                "data": {},
                "timestamp": 0,
            }))

        while True:
            try:
                msg = json.loads(await websocket.receive_text())
            except (KeyError, TypeError, ValueError):  # binary frame or bad JSON
                continue
            if not isinstance(msg, dict):
                continue
            action = msg.get("action")

            if action == "reset":
                if pipeline:
                    pipeline.reset_conversation()
                await websocket.send_text(json.dumps({
                    "state": "idle",
                    "data": {"info": "conversation_reset"},
                    "timestamp": 0,
                }))

            elif action == "mute":
                if pipeline:
                    pipeline.mute()
                await websocket.send_text(json.dumps({
                    "state": pipeline.state.value if pipeline else "idle",
                    "data": {"info": "muted"},
                    "timestamp": 0,
                }))

            elif action == "unmute":
                if pipeline:
                    pipeline.unmute()
                await websocket.send_text(json.dumps({
                    "state": pipeline.state.value if pipeline else "idle",
                    "data": {"info": "unmuted"},
                    "timestamp": 0,
                }))

            elif action == "send_text":
                text = msg.get("text")
                if not isinstance(text, str) or not text.strip() or not pipeline:
                    continue
                if len(text) > MAX_TEXT_CHARS:
                    data = {"error": f"Message too long (max {MAX_TEXT_CHARS} characters)."}
                elif not pipeline.submit_text(text.strip()):
                    data = {"info": "busy"}  # one turn at a time; rejected, not queued
                else:
                    continue
                await websocket.send_text(json.dumps({
                    "state": pipeline.state.value,
                    "data": data,
                    "timestamp": 0,
                }))

            elif action == "set_language":
                # "auto" = reply in the language the user spoke
                choice = msg.get("language")
                if pipeline and isinstance(choice, str) and (choice == "auto" or choice in TTS_LANGUAGES):
                    pipeline.set_voice_language(None if choice == "auto" else choice)
                await websocket.send_text(json.dumps({
                    "state": pipeline.state.value if pipeline else "idle",
                    "data": {"voice_language": (pipeline.voice_language if pipeline else None) or "auto"},
                    "timestamp": 0,
                }))

            elif action == "interrupt":
                if pipeline:
                    pipeline.interrupt()
                await websocket.send_text(json.dumps({
                    "state": pipeline.state.value if pipeline else "idle",
                    "data": {"info": "interrupted"},
                    "timestamp": 0,
                }))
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
    return {
        "status": "ok",
        "pipeline_state": pipeline.state.value if pipeline else "not_started",
        "muted": pipeline.muted if pipeline else False,
        "speaking": pipeline.state == PipelineState.SPEAKING if pipeline else False,
        "voice_language": (pipeline.voice_language if pipeline else None) or "auto",
    }
