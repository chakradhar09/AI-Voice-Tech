from io import BytesIO
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import soundfile as sf

from src.models.audio import SpeechSegment
from src.models.transcription import TranscriptionResult, WordTimestamp
from src.services.stt import SarvamSpeechToTextService


def _make_segment(duration_s: float = 1.0) -> SpeechSegment:
    sample_rate = 16_000
    samples = np.random.randn(int(sample_rate * duration_s)).astype(np.float32) * 0.1
    return SpeechSegment(samples=samples, start_time=0.0, end_time=duration_s, sample_rate=sample_rate)


@patch("src.services.stt.make_client")
class TestSarvamSTT:
    def _respond(self, mock_make_client: MagicMock, payload: dict) -> MagicMock:
        client = mock_make_client.return_value
        client.post.return_value.json.return_value = payload
        return client

    def test_transcribe_returns_result(self, mock_make_client: MagicMock) -> None:
        self._respond(mock_make_client, {"transcript": " నమస్కారం ", "language_code": "te-IN"})
        result = SarvamSpeechToTextService(api_key="k").transcribe(_make_segment())

        assert isinstance(result, TranscriptionResult)
        assert result.text == "నమస్కారం"
        assert result.language == "te-IN"
        assert result.duration_seconds == pytest.approx(1.0)

    def test_transcribe_empty_response(self, mock_make_client: MagicMock) -> None:
        self._respond(mock_make_client, {"transcript": None, "language_code": None})
        result = SarvamSpeechToTextService(api_key="k").transcribe(_make_segment())
        assert result.text == ""
        assert result.language is None

    def test_request_is_auto_detect_wav(self, mock_make_client: MagicMock) -> None:
        client = self._respond(mock_make_client, {"transcript": "ok"})
        SarvamSpeechToTextService(api_key="k").transcribe(_make_segment(0.5))

        assert client.post.call_args.args[0] == "/speech-to-text"
        name, wav, mime = client.post.call_args.kwargs["files"]["file"]
        data, sr = sf.read(BytesIO(wav))
        assert (name, mime, sr, len(data)) == ("segment.wav", "audio/wav", 16_000, 8_000)
        assert client.post.call_args.kwargs["data"] == {
            "model": "saaras:v4",
            "mode": "transcribe",
            "language_code": "unknown",
        }

    def test_long_audio_clipped_to_rest_limit(self, mock_make_client: MagicMock) -> None:
        self._respond(mock_make_client, {"transcript": "long"})
        result = SarvamSpeechToTextService(api_key="k").transcribe(_make_segment(31.0))
        assert result.duration_seconds == pytest.approx(30.0)


class TestWordTimestamp:
    def test_creation(self) -> None:
        wt = WordTimestamp(text="hello", start=0.0, end=0.5)
        assert (wt.text, wt.start, wt.end) == ("hello", 0.0, 0.5)

    def test_optional_times(self) -> None:
        wt = WordTimestamp(text="test")
        assert wt.start is None and wt.end is None


class TestTranscriptionResult:
    def test_creation(self) -> None:
        result = TranscriptionResult(text="Hello world", language="en", duration_seconds=1.0)
        assert result.text == "Hello world"
        assert result.words == []

    def test_with_words(self) -> None:
        result = TranscriptionResult(text="hi", words=[WordTimestamp(text="hi", start=0.0, end=0.3)])
        assert len(result.words) == 1
