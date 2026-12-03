import asyncio
import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.api import app as app_module
from src.core.config import config

BASE_URL = f"http://localhost:{config.port}"
WS_URL = f"ws://localhost:{config.port}/ws"  # TestClient would send Host: testserver


@pytest.fixture
def pipeline() -> MagicMock:
    mock = MagicMock()
    mock.state.value = "listening"
    mock.load_knowledge.return_value = 0
    mock.muted = False
    mock.voice_language = None
    mock.mic_error = None
    return mock


@pytest.fixture
def client(pipeline: MagicMock):
    with patch("src.api.app.VoicePipeline", return_value=pipeline):
        with TestClient(app_module.app, base_url=BASE_URL) as c:
            yield c
    app_module.connected_clients.clear()


def _recv(ws) -> dict:
    return json.loads(ws.receive_text())


def test_health_reports_state_mute_language_and_mic(client: TestClient, pipeline: MagicMock) -> None:
    pipeline.muted = True
    pipeline.voice_language = "te-IN"
    data = client.get("/health").json()
    assert data == {
        "status": "ok",
        "microphone": "ok",
        "pipeline_state": "listening",
        "muted": True,
        "voice_language": "te-IN",
    }

    pipeline.mic_error = "Couldn't open the microphone."
    data = client.get("/health").json()
    assert data["status"] == "degraded" and data["microphone"] == "Couldn't open the microphone."


def test_index_and_static_assets(client: TestClient) -> None:
    page = client.get("/")
    assert page.status_code == 200 and "text/html" in page.headers["content-type"]
    assert "Voice AI Tech" in page.text and "/static/app.js" in page.text
    assert page.headers["cache-control"] == "no-cache"

    css = client.get("/static/styles.css?v=1")
    assert "--paper:" in css.text
    assert "immutable" in css.headers["cache-control"]  # versioned URLs cache for good
    assert "new WebSocket" in client.get("/static/app.js").text


def test_hidden_files_are_not_served(client: TestClient) -> None:
    assert client.get("/static/.ruff_cache/CACHEDIR.TAG").status_code == 404
    assert client.get("/static/.env").status_code == 404


def test_foreign_host_header_is_rejected(client: TestClient) -> None:
    # DNS rebinding: an attacker's hostname resolving to 127.0.0.1.
    assert client.get("/health", headers={"host": "evil.example:8000"}).status_code == 400


def test_hello_frame_carries_state_mute_and_language(client: TestClient, pipeline: MagicMock) -> None:
    pipeline.muted = True
    pipeline.voice_language = "hi-IN"
    with client.websocket_connect(WS_URL) as ws:
        msg = _recv(ws)
    assert msg["state"] == "listening"
    assert msg["data"] == {"info": "hello", "muted": True, "voice_language": "hi-IN"}


def test_reset_action(client: TestClient, pipeline: MagicMock) -> None:
    with client.websocket_connect(WS_URL) as ws:
        _recv(ws)
        ws.send_text(json.dumps({"action": "reset"}))
        msg = _recv(ws)
    assert msg["data"]["info"] == "conversation_reset"
    assert msg["state"] == "listening"  # the real state, not "idle"
    pipeline.reset_conversation.assert_called_once()
    pipeline.stop_audio.assert_called_once()


def test_hello_frame_carries_a_mic_error(client: TestClient, pipeline: MagicMock) -> None:
    pipeline.mic_error = "Couldn't open the microphone."
    pipeline.state.value = "error"
    with client.websocket_connect(WS_URL) as ws:
        msg = _recv(ws)
    assert msg["state"] == "error" and msg["data"]["error"] == "Couldn't open the microphone."


def test_mute_and_unmute_are_broadcast_to_every_tab(client: TestClient, pipeline: MagicMock) -> None:
    with client.websocket_connect(WS_URL) as a, client.websocket_connect(WS_URL) as b:
        _recv(a), _recv(b)
        a.send_text(json.dumps({"action": "mute"}))
        assert _recv(a)["data"]["info"] == "muted"
        assert _recv(b)["data"]["info"] == "muted"  # the other tab follows
        a.send_text(json.dumps({"action": "unmute"}))
        assert _recv(a)["data"]["info"] == "unmuted"
    pipeline.mute.assert_called_once()
    pipeline.unmute.assert_called_once()


def test_send_text_submits_without_reply(client: TestClient, pipeline: MagicMock) -> None:
    pipeline.submit_text.return_value = True
    with client.websocket_connect(WS_URL) as ws:
        _recv(ws)
        ws.send_text(json.dumps({"action": "send_text", "text": "  Hello  "}))
        ws.send_text(json.dumps({"action": "reset"}))
        assert _recv(ws)["data"]["info"] == "conversation_reset"  # no frame for the accepted text
    pipeline.submit_text.assert_called_once_with("Hello")


def test_interrupt_has_no_direct_reply(client: TestClient, pipeline: MagicMock) -> None:
    # The pipeline broadcasts LISTENING/interrupted itself; the socket adds nothing.
    with client.websocket_connect(WS_URL) as ws:
        _recv(ws)
        ws.send_text(json.dumps({"action": "interrupt"}))
        ws.send_text(json.dumps({"action": "reset"}))
        assert _recv(ws)["data"]["info"] == "conversation_reset"
    pipeline.cancel_turn.assert_called_once()  # before any other tab can start a turn
    assert pipeline.stop_audio.call_count == 2  # once for the interrupt, once for the reset


def test_language_choice_reaches_every_tab(client: TestClient, pipeline: MagicMock) -> None:
    def choose(language: str | None) -> None:
        pipeline.voice_language = language

    pipeline.set_voice_language.side_effect = choose
    with client.websocket_connect(WS_URL) as a, client.websocket_connect(WS_URL) as b:
        _recv(a), _recv(b)
        a.send_text(json.dumps({"action": "set_language", "language": "te-IN"}))
        assert _recv(a)["data"]["voice_language"] == "te-IN"
        assert _recv(b)["data"]["voice_language"] == "te-IN"


def test_set_language(client: TestClient, pipeline: MagicMock) -> None:
    with client.websocket_connect(WS_URL) as ws:
        _recv(ws)
        ws.send_text(json.dumps({"action": "set_language", "language": "ta-IN"}))
        _recv(ws)
        ws.send_text(json.dumps({"action": "set_language", "language": "auto"}))
        _recv(ws)
        ws.send_text(json.dumps({"action": "set_language", "language": "xx-XX"}))
        _recv(ws)
    assert [c.args[0] for c in pipeline.set_voice_language.call_args_list] == ["ta-IN", None]


def test_websocket_rejects_foreign_origin(client: TestClient) -> None:
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(WS_URL, headers={"origin": "https://evil.example"}):
            pass
    assert exc.value.code == 1008

    with client.websocket_connect(WS_URL, headers={"origin": BASE_URL}) as ws:
        assert _recv(ws)["data"]["info"] == "hello"


def test_websocket_skips_invalid_messages(client: TestClient, pipeline: MagicMock) -> None:
    with client.websocket_connect(WS_URL) as ws:
        _recv(ws)
        ws.send_text("not json")
        ws.send_text("[1, 2]")
        ws.send_bytes(b"\x00")
        ws.send_text("[" * 100_000)  # far over the size cap
        ws.send_text("[" * 5000 + "]" * 5000)  # nesting deep enough to hit recursion limits
        ws.send_text(json.dumps({"action": "send_text", "text": 42}))
        ws.send_text(json.dumps({"action": "set_language", "language": ["x"]}))
        assert _recv(ws)["data"]["voice_language"]  # socket still alive

        ws.send_text(json.dumps({"action": "send_text", "text": "x" * 2001}))
        assert "too long" in _recv(ws)["data"]["error"]

        pipeline.submit_text.return_value = False
        ws.send_text(json.dumps({"action": "send_text", "text": " hi "}))
        assert _recv(ws)["data"]["info"] == "busy"
    pipeline.submit_text.assert_called_once_with("hi")


def test_broadcast_drops_and_closes_failed_clients() -> None:
    good, bad = AsyncMock(), AsyncMock()
    bad.send_text.side_effect = RuntimeError("closed")
    app_module.connected_clients[:] = [bad, good]
    try:
        asyncio.run(app_module._broadcast("msg"))
        good.send_text.assert_awaited_once_with("msg")
        assert app_module.connected_clients == [good]
        bad.close.assert_awaited_once()  # so the page notices and reconnects
    finally:
        app_module.connected_clients.clear()
