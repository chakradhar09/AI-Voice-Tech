from __future__ import annotations

from io import BytesIO
from typing import Any

from elevenlabs import ElevenLabs
import soundfile as sf

from src.models.audio import SpeechSegment
from src.models.transcription import TranscriptionResult, WordTimestamp


class ElevenLabsSpeechToTextService:
    def __init__(self, api_key: str, model_id: str = "scribe_v1") -> None:
        self._client = ElevenLabs(api_key=api_key)
        self._model_id = model_id

    def transcribe(self, segment: SpeechSegment) -> TranscriptionResult:
        audio_file = self._to_wav_file(segment)
        response = self._client.speech_to_text.convert(
            file=audio_file,
            model_id=self._model_id,
        )
        payload = response.__dict__ if hasattr(response, "__dict__") else response
        text = self._read_value(payload, "text") or self._read_value(payload, "transcript") or ""
        language = self._read_value(payload, "language")
        duration = self._read_value(payload, "duration")
        words = self._parse_words(self._read_value(payload, "words") or [])
        return TranscriptionResult(
            text=text.strip(),
            language=language,
            duration_seconds=float(duration) if duration is not None else None,
            words=words,
        )

    def _to_wav_file(self, segment: SpeechSegment) -> BytesIO:
        audio_file = BytesIO()
        sf.write(audio_file, segment.samples, segment.sample_rate, format="WAV")
        audio_file.seek(0)
        audio_file.name = "segment.wav"
        return audio_file

    def _parse_words(self, words_payload: list[Any]) -> list[WordTimestamp]:
        parsed_words: list[WordTimestamp] = []
        for word in words_payload:
            parsed_words.append(
                WordTimestamp(
                    text=self._read_value(word, "text") or "",
                    start=self._to_float(self._read_value(word, "start")),
                    end=self._to_float(self._read_value(word, "end")),
                )
            )
        return parsed_words

    def _read_value(self, payload: Any, key: str) -> Any:
        if isinstance(payload, dict):
            return payload.get(key)
        return getattr(payload, key, None)

    def _to_float(self, value: Any) -> float | None:
        return float(value) if value is not None else None
