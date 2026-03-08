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
        assert "Voice AI Pipeline" in response.text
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
        assert "--bg:" in css_response.text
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
