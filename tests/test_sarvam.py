from unittest.mock import MagicMock, patch

import httpx
import pytest

from src.services.sarvam import TTS_LANGUAGES, detect_text_language, post


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Hello, how are you?", "en-IN"),
        ("నమస్కారం, ఎలా ఉన్నారు?", "te-IN"),
        ("नमस्ते, आप कैसे हैं?", "hi-IN"),
        ("வணக்கம்", "ta-IN"),
        ("ನಮಸ್ಕಾರ", "kn-IN"),
        ("നമസ്കാരം", "ml-IN"),
        ("নমস্কার", "bn-IN"),
        ("નમસ્તે", "gu-IN"),
        ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ", "pa-IN"),
        ("ନମସ୍କାର", "od-IN"),
        ("मेरा order confirm हो गया", "hi-IN"),  # code-mixed: Devanagari letters win
        ("Please confirm my order नमस्ते", "en-IN"),  # mostly Latin
        ("12345 !?", "en-IN"),
        ("", "en-IN"),
    ],
)
def test_detect_text_language(text: str, expected: str) -> None:
    assert detect_text_language(text) == expected
    assert detect_text_language(text) in TTS_LANGUAGES


def test_services_share_one_client_until_closed() -> None:
    from src.services.sarvam import close_clients, make_client

    client = make_client("k")
    assert make_client("k") is client  # one connection pool for STT, LLM, RAG and TTS
    close_clients()
    assert client.is_closed
    fresh = make_client("k")
    assert fresh is not client
    close_clients()


def _client(*responses: object) -> MagicMock:
    client = MagicMock()
    client.post.side_effect = list(responses)
    return client


def _resp(status: int, headers: dict | None = None) -> httpx.Response:
    return httpx.Response(status, headers=headers, request=httpx.Request("POST", "https://api.sarvam.ai/x"))


@patch("src.services.sarvam.time.sleep")
def test_post_retries_once_on_rate_limit(sleep: MagicMock) -> None:
    client = _client(_resp(429, {"retry-after": "1"}), _resp(200))
    assert post(client, "/x").status_code == 200
    sleep.assert_called_once_with(1.0)


@patch("src.services.sarvam.time.sleep")
def test_post_gives_up_after_one_retry(sleep: MagicMock) -> None:
    client = _client(_resp(503), _resp(503))
    with pytest.raises(httpx.HTTPStatusError):
        post(client, "/x")
    assert client.post.call_count == 2


@patch("src.services.sarvam.time.sleep")
def test_post_retries_connect_errors_but_not_timeouts(sleep: MagicMock) -> None:
    assert post(_client(httpx.ConnectError("down"), _resp(200)), "/x").status_code == 200
    client = _client(httpx.ReadTimeout("slow"), _resp(200))
    with pytest.raises(httpx.ReadTimeout):
        post(client, "/x")  # the request may have been processed: never sent twice
    assert client.post.call_count == 1


@patch("src.services.sarvam.time.sleep")
def test_post_does_not_retry_client_errors(sleep: MagicMock) -> None:
    client = _client(_resp(401), _resp(200))
    with pytest.raises(httpx.HTTPStatusError):
        post(client, "/x")
    sleep.assert_not_called()
