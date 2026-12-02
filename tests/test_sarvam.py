import pytest

from src.services.sarvam import TTS_LANGUAGES, detect_text_language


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
