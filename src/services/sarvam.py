"""Shared Sarvam AI HTTP client. Every Sarvam service builds its client here."""

from __future__ import annotations

import time

import httpx

SARVAM_BASE_URL = "https://api.sarvam.ai"

# Languages Bulbul TTS can speak. Saaras STT detects more, so TTS falls back to en-IN.
LANGUAGE_NAMES = {
    "en-IN": "English",
    "hi-IN": "Hindi",
    "bn-IN": "Bengali",
    "gu-IN": "Gujarati",
    "kn-IN": "Kannada",
    "ml-IN": "Malayalam",
    "mr-IN": "Marathi",
    "od-IN": "Odia",
    "pa-IN": "Punjabi",
    "ta-IN": "Tamil",
    "te-IN": "Telugu",
}
TTS_LANGUAGES = frozenset(LANGUAGE_NAMES)

# Unicode block start -> language. Each Indic script owns a 128-code-point block.
_SCRIPT_BLOCKS = {
    0x0900: "hi-IN",  # Devanagari (also Marathi; Hindi is the safer default)
    0x0980: "bn-IN",
    0x0A00: "pa-IN",  # Gurmukhi
    0x0A80: "gu-IN",
    0x0B00: "od-IN",
    0x0B80: "ta-IN",
    0x0C00: "te-IN",
    0x0C80: "kn-IN",
    0x0D00: "ml-IN",
}


def detect_text_language(text: str) -> str:
    """Language of typed text from its script; Latin or unknown script -> en-IN.

    ponytail: script only, so romanized Hindi ("kaise ho") reads as English and
    Marathi reads as Hindi. Use Sarvam's language-identification API if that matters.
    """
    # Count words, not characters: Indic vowel signs make character counts uneven.
    counts: dict[str, int] = {}
    latin = 0
    for word in text.split():
        letter = next((ch for ch in word if ch.isalpha()), None)
        if letter is None:
            continue
        lang = _SCRIPT_BLOCKS.get(ord(letter) & ~0x7F)
        if lang:
            counts[lang] = counts.get(lang, 0) + 1
        elif letter.isascii():
            latin += 1
    if not counts or latin > max(counts.values()):
        return "en-IN"
    return max(counts, key=counts.get)


_clients: dict[str, httpx.Client] = {}

# Fail fast when Sarvam can't be reached; allow time for a long reply to be generated.
TIMEOUT = httpx.Timeout(20.0, connect=5.0)
RETRY_STATUS = frozenset({429, 502, 503, 504})


def make_client(api_key: str) -> httpx.Client:
    """One shared client per key, so all services reuse its connection pool and TLS sessions."""
    client = _clients.get(api_key)
    if client is None or client.is_closed:
        client = _clients[api_key] = httpx.Client(
            base_url=SARVAM_BASE_URL,
            headers={"api-subscription-key": api_key},
            timeout=TIMEOUT,
        )
    return client


def _retry_delay(response: httpx.Response) -> float:
    try:
        seconds = float(response.headers.get("retry-after", 0.5))
    except ValueError:
        seconds = 0.5
    return min(max(seconds, 0.2), 2.0)  # a voice turn can't wait longer than that


def post(client: httpx.Client, url: str, **kwargs: object) -> httpx.Response:
    """POST with one retry on rate limits, gateway errors and failed connections.

    Read timeouts are not retried: the request may already have been processed.
    Raises httpx.HTTPStatusError on a final error status.
    """
    for attempt in range(2):
        try:
            response = client.post(url, **kwargs)
        except httpx.ConnectError:
            if attempt:
                raise
            time.sleep(0.5)
            continue
        if response.status_code in RETRY_STATUS and not attempt:
            time.sleep(_retry_delay(response))
            continue
        response.raise_for_status()
        return response
    raise AssertionError("unreachable")


def close_clients() -> None:
    while _clients:
        _clients.popitem()[1].close()
