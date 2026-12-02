from __future__ import annotations

from io import BytesIO

import soundfile as sf

from src.models.audio import SpeechSegment
from src.models.transcription import TranscriptionResult
from src.services.sarvam import make_client

# Sarvam's REST /speech-to-text rejects audio longer than 30 s.
MAX_REST_SECONDS = 30


class SarvamSpeechToTextService:
    """Speech-to-text with Sarvam Saaras. Detects the spoken language automatically."""

    def __init__(self, api_key: str, model: str = "saaras:v4", mode: str = "transcribe") -> None:
        self._client = make_client(api_key)
        self._model = model
        self._mode = mode

    def transcribe(self, segment: SpeechSegment) -> TranscriptionResult:
        # ponytail: clips to the first 30 s; move to Sarvam's streaming STT if longer
        # monologues matter.
        samples = segment.samples[: segment.sample_rate * MAX_REST_SECONDS]
        wav = BytesIO()
        sf.write(wav, samples, segment.sample_rate, format="WAV")

        response = self._client.post(
            "/speech-to-text",
            files={"file": ("segment.wav", wav.getvalue(), "audio/wav")},
            data={"model": self._model, "mode": self._mode, "language_code": "unknown"},
        )
        response.raise_for_status()
        payload = response.json()
        return TranscriptionResult(
            text=(payload.get("transcript") or "").strip(),
            language=payload.get("language_code"),
            duration_seconds=len(samples) / segment.sample_rate,
        )
