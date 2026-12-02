from __future__ import annotations

import base64
import threading
from io import BytesIO

import numpy as np
import sounddevice as sd
import soundfile as sf

from src.services.sarvam import TTS_LANGUAGES, make_client


class TTSService:
    """Text-to-speech with Sarvam Bulbul, played through the default speaker."""

    def __init__(
        self,
        api_key: str,
        model: str = "bulbul:v4-flash",
        speaker: str | None = None,
        default_language: str = "en-IN",
    ) -> None:
        self._client = make_client(api_key)
        self._model = model
        self._speaker = speaker
        self._default_language = default_language
        self._playback_lock = threading.Lock()
        self._is_playing = False
        self._stop_flag = threading.Event()

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def speak(self, text: str, language: str | None = None) -> None:
        """Generate speech in `language` (BCP-47, e.g. te-IN) and play it (blocking)."""
        if not text.strip():
            return

        self._stop_flag.clear()
        audio_bytes = self._synthesize(text, language)

        if self._stop_flag.is_set() or not audio_bytes:
            return

        self._play_audio_bytes(audio_bytes)

    def stop(self) -> None:
        """Stop current playback immediately (barge-in) and skip pending audio."""
        self._stop_flag.set()
        if self._is_playing:
            sd.stop()

    def _synthesize(self, text: str, language: str | None) -> bytes:
        payload = {
            "text": text,
            "language_code": language if language in TTS_LANGUAGES else self._default_language,
            "model": self._model,
        }
        if self._speaker:
            payload["speaker"] = self._speaker
        response = self._client.post("/text-to-speech", json=payload)
        response.raise_for_status()
        audios = response.json().get("audios") or []
        return base64.b64decode(audios[0]) if audios else b""

    def _play_audio_bytes(self, audio_bytes: bytes) -> None:
        """Decode WAV bytes and play via sounddevice."""
        try:
            data, sr = sf.read(BytesIO(audio_bytes), dtype="float32")
        except Exception:
            return

        if self._stop_flag.is_set():
            return

        # Windows output devices wake up slowly (first words smeared) and drop the last
        # buffer (sentence cut off), so pad both ends with silence and use a larger buffer.
        lead, tail = np.zeros((int(sr * 0.15),) + data.shape[1:], np.float32), np.zeros((int(sr * 0.35),) + data.shape[1:], np.float32)
        data = np.concatenate([lead, data, tail])

        with self._playback_lock:
            self._is_playing = True
            try:
                sd.play(data, samplerate=sr, latency="high")
                sd.wait()
            finally:
                self._is_playing = False
