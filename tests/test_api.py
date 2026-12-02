import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient


@patch("src.api.app.VoicePipeline")
def test_health_endpoint(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "listening"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"


@patch("src.api.app.VoicePipeline")
def test_index_returns_html(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        response = client.get("/")
        assert response.status_code == 200
        assert "Voice AI Tech" in response.text
        assert "/static/styles.css" in response.text
        assert "/static/app.js" in response.text
        assert "text/html" in response.headers["content-type"]


@patch("src.api.app.VoicePipeline")
def test_static_assets_are_served(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        css_response = client.get("/static/styles.css")
        js_response = client.get("/static/app.js")

        assert css_response.status_code == 200
        assert "--paper:" in css_response.text
        assert js_response.status_code == 200
        assert "new WebSocket" in js_response.text


@patch("src.api.app.VoicePipeline")
def test_websocket_connect_and_receive(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["state"] == "idle"


@patch("src.api.app.VoicePipeline")
def test_websocket_reset_action(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            # Receive initial state
            websocket.receive_text()

            # Send reset action
            websocket.send_text(json.dumps({"action": "reset"}))
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["data"]["info"] == "conversation_reset"
            mock_pipeline.reset_conversation.assert_called_once()


@patch("src.api.app.VoicePipeline")
def test_websocket_mute_action(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "listening"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.receive_text()

            websocket.send_text(json.dumps({"action": "mute"}))
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["data"]["info"] == "muted"
            mock_pipeline.mute.assert_called_once()


@patch("src.api.app.VoicePipeline")
def test_websocket_unmute_action(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "listening"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.receive_text()

            websocket.send_text(json.dumps({"action": "unmute"}))
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["data"]["info"] == "unmuted"
            mock_pipeline.unmute.assert_called_once()


@patch("src.api.app.VoicePipeline")
def test_websocket_send_text_action(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.receive_text()
            websocket.send_text(json.dumps({"action": "send_text", "text": "Hello"}))
            # No response expected (text is processed async in a thread)
            # Just verify the connection stays open
            websocket.send_text(json.dumps({"action": "reset"}))
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["data"]["info"] == "conversation_reset"


@patch("src.api.app.VoicePipeline")
def test_health_includes_muted_state(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline.muted = True
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        response = client.get("/health")
        data = response.json()
        assert data["muted"] is True


@patch("src.api.app.VoicePipeline")
def test_websocket_interrupt_action(mock_pipeline_cls: MagicMock) -> None:
    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "speaking"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline_cls.return_value = mock_pipeline

    from src.api.app import app

    with TestClient(app) as client:
        with client.websocket_connect("/ws") as websocket:
            websocket.receive_text()

            websocket.send_text(json.dumps({"action": "interrupt"}))
            data = websocket.receive_text()
            msg = json.loads(data)
            assert msg["data"]["info"] == "interrupted"
            mock_pipeline.interrupt.assert_called_once()


def _client_with_pipeline(mock_pipeline_cls: MagicMock) -> tuple[TestClient, MagicMock]:
    from src.api.app import app

    mock_pipeline = MagicMock()
    mock_pipeline.state.value = "idle"
    mock_pipeline.load_knowledge.return_value = 0
    mock_pipeline.voice_language = None
    mock_pipeline_cls.return_value = mock_pipeline
    return TestClient(app), mock_pipeline


@patch("src.api.app.VoicePipeline")
def test_websocket_rejects_foreign_origin(mock_pipeline_cls: MagicMock) -> None:
    from starlette.websockets import WebSocketDisconnect

    from src.core.config import config

    client, _ = _client_with_pipeline(mock_pipeline_cls)
    with client:
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect("/ws", headers={"origin": "https://evil.example"}):
                pass
        assert exc.value.code == 1008

        with client.websocket_connect("/ws", headers={"origin": f"http://localhost:{config.port}"}) as ws:
            assert json.loads(ws.receive_text())["state"] == "idle"


@patch("src.api.app.VoicePipeline")
def test_websocket_skips_invalid_messages(mock_pipeline_cls: MagicMock) -> None:
    client, mock_pipeline = _client_with_pipeline(mock_pipeline_cls)
    with client, client.websocket_connect("/ws") as ws:
        ws.receive_text()
        ws.send_text("not json")
        ws.send_text("[1, 2]")
        ws.send_bytes(b"\x00")
        ws.send_text(json.dumps({"action": "send_text", "text": 42}))
        ws.send_text(json.dumps({"action": "set_language", "language": ["x"]}))
        assert json.loads(ws.receive_text())["data"]["voice_language"]  # socket still alive

        ws.send_text(json.dumps({"action": "send_text", "text": "x" * 2001}))
        assert "too long" in json.loads(ws.receive_text())["data"]["error"]

        mock_pipeline.submit_text.return_value = False
        ws.send_text(json.dumps({"action": "send_text", "text": " hi "}))
        assert json.loads(ws.receive_text())["data"]["info"] == "busy"
        mock_pipeline.submit_text.assert_called_once_with("hi")


def test_broadcast_drops_failed_clients_and_still_delivers() -> None:
    import asyncio

    from src.api import app as app_module

    good, bad = AsyncMock(), AsyncMock()
    bad.send_text.side_effect = RuntimeError("closed")
    app_module.connected_clients[:] = [bad, good]
    try:
        asyncio.run(app_module._broadcast("msg"))
        good.send_text.assert_awaited_once_with("msg")
        assert app_module.connected_clients == [good]
    finally:
        app_module.connected_clients.clear()
