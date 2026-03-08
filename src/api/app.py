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


pipeline: VoicePipeline | None = None
pipeline_thread: threading.Thread | None = None
connected_clients: list[WebSocket] = []
STATIC_DIR = Path(__file__).resolve().parent / "static"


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

    if pipeline:
        pipeline.stop()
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
    disconnected: list[WebSocket] = []
    for ws in connected_clients:
        try:
            await ws.send_text(message)
        except Exception:
            disconnected.append(ws)
    for ws in disconnected:
        if ws in connected_clients:
            connected_clients.remove(ws)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    global _loop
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
            data = await websocket.receive_text()
            msg = json.loads(data)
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
                text = msg.get("text", "").strip()
                if text and pipeline:
                    import threading as _t
                    _t.Thread(
                        target=pipeline.process_text_input,
                        args=(text,),
                        daemon=True,
                    ).start()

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
    }
