from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.models.audio import SpeechSegment
from src.models.transcription import TranscriptionResult, WordTimestamp
from src.services.stt import ElevenLabsSpeechToTextService


class TestElevenLabsSTT:
    def _make_segment(self, duration_s: float = 1.0) -> SpeechSegment:
        sample_rate = 16_000
        samples = np.random.randn(int(sample_rate * duration_s)).astype(np.float32) * 0.1
        return SpeechSegment(
            samples=samples,
            start_time=0.0,
            end_time=duration_s,
            sample_rate=sample_rate,
        )

    @patch("src.services.stt.ElevenLabs")
    def test_transcribe_returns_result(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        mock_response = SimpleNamespace(
            text="Hello world",
            language="en",
            duration=1.0,
            words=[
                {"text": "Hello", "start": 0.0, "end": 0.5},
                {"text": "world", "start": 0.5, "end": 1.0},
            ],
        )
        mock_client.speech_to_text.convert.return_value = mock_response

        stt = ElevenLabsSpeechToTextService(api_key="test-key")
        segment = self._make_segment()
        result = stt.transcribe(segment)

        assert isinstance(result, TranscriptionResult)
        assert result.text == "Hello world"
        assert result.language == "en"
        assert result.duration_seconds == pytest.approx(1.0)
        assert len(result.words) == 2

    @patch("src.services.stt.ElevenLabs")
    def test_transcribe_empty_response(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        mock_response = SimpleNamespace(text="", language=None, duration=None, words=[])
        mock_client.speech_to_text.convert.return_value = mock_response

        stt = ElevenLabsSpeechToTextService(api_key="test-key")
        result = stt.transcribe(self._make_segment())

        assert result.text == ""
        assert result.language is None
        assert result.words == []

    @patch("src.services.stt.ElevenLabs")
    def test_transcribe_dict_response(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        mock_response = {
            "text": "Test transcript",
            "language": "en",
            "duration": 0.5,
            "words": [],
        }
        mock_client.speech_to_text.convert.return_value = mock_response

        stt = ElevenLabsSpeechToTextService(api_key="test-key")
        result = stt.transcribe(self._make_segment())
        assert result.text == "Test transcript"

    @patch("src.services.stt.ElevenLabs")
    def test_wav_file_created_correctly(self, mock_elevenlabs_cls: MagicMock) -> None:
        mock_client = MagicMock()
        mock_elevenlabs_cls.return_value = mock_client

        mock_response = SimpleNamespace(text="ok", language=None, duration=None, words=[])
        mock_client.speech_to_text.convert.return_value = mock_response

        stt = ElevenLabsSpeechToTextService(api_key="test-key")
        segment = self._make_segment(0.5)
        stt.transcribe(segment)

        call_args = mock_client.speech_to_text.convert.call_args
        file_arg = call_args.kwargs.get("file") or call_args[1].get("file")
        assert isinstance(file_arg, BytesIO)
        assert file_arg.name == "segment.wav"


class TestWordTimestamp:
    def test_creation(self) -> None:
        wt = WordTimestamp(text="hello", start=0.0, end=0.5)
        assert wt.text == "hello"
        assert wt.start == 0.0
        assert wt.end == 0.5

    def test_optional_times(self) -> None:
        wt = WordTimestamp(text="test")
        assert wt.start is None
        assert wt.end is None


class TestTranscriptionResult:
    def test_creation(self) -> None:
        result = TranscriptionResult(text="Hello world", language="en", duration_seconds=1.0)
        assert result.text == "Hello world"
        assert result.words == []

    def test_with_words(self) -> None:
        words = [WordTimestamp(text="hi", start=0.0, end=0.3)]
        result = TranscriptionResult(text="hi", words=words)
        assert len(result.words) == 1
