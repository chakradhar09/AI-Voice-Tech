from unittest.mock import MagicMock, patch, PropertyMock
import threading

import numpy as np
import pytest

from src.core.config import AppConfig
from src.core.pipeline import PipelineEvent, PipelineState, VoicePipeline
from src.models.audio import AudioFrame, SpeechSegment
from src.models.transcription import TranscriptionResult


class TestPipelineState:
    def test_state_values(self) -> None:
        assert PipelineState.IDLE.value == "idle"
        assert PipelineState.LISTENING.value == "listening"
        assert PipelineState.TRANSCRIBING.value == "transcribing"
        assert PipelineState.THINKING.value == "thinking"
        assert PipelineState.SPEAKING.value == "speaking"


class TestPipelineEvent:
    def test_creation(self) -> None:
        event = PipelineEvent(state=PipelineState.LISTENING)
        assert event.state == PipelineState.LISTENING
        assert event.data == {}
        assert event.timestamp > 0

    def test_with_data(self) -> None:
        event = PipelineEvent(state=PipelineState.TRANSCRIBING, data={"text": "hello"})
        assert event.data["text"] == "hello"


@patch("src.core.pipeline.AudioInputStream")
@patch("src.core.pipeline.NoiseSuppressor")
@patch("src.core.pipeline.EnergyVoiceActivityDetector")
@patch("src.core.pipeline.SpeechSegmentAccumulator")
class TestVoicePipeline:
    def _make_config(self, **overrides) -> AppConfig:
        defaults = {
            "gemini_api_key": None,
            "elevenlabs_api_key": None,
        }
        defaults.update(overrides)
        return AppConfig(**defaults)

    def test_initial_state_is_idle(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)
        assert pipeline.state == PipelineState.IDLE

    def test_no_services_without_keys(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)
        assert pipeline._stt is None
        assert pipeline._llm is None
        assert pipeline._rag is None
        assert pipeline._tts is None

    @patch("src.core.pipeline.TTSService")
    @patch("src.core.pipeline.RAGService")
    @patch("src.core.pipeline.GeminiLLMService")
    @patch("src.core.pipeline.ElevenLabsSpeechToTextService")
    def test_services_created_with_keys(
        self,
        mock_stt_cls: MagicMock,
        mock_llm_cls: MagicMock,
        mock_rag_cls: MagicMock,
        mock_tts_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(
            gemini_api_key="gkey",
            elevenlabs_api_key="ekey",
        )
        pipeline = VoicePipeline(config)
        assert pipeline._stt is not None
        assert pipeline._llm is not None
        assert pipeline._rag is not None
        assert pipeline._tts is not None

    def test_listener_receives_events(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)

        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)
        pipeline._emit(PipelineState.LISTENING, info="test")

        assert len(events) == 1
        assert events[0].state == PipelineState.LISTENING
        assert events[0].data["info"] == "test"

    def test_emit_updates_state(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)
        pipeline._emit(PipelineState.THINKING)
        assert pipeline.state == PipelineState.THINKING

    def test_load_knowledge_no_rag(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)
        assert pipeline.load_knowledge() == 0

    @patch("src.core.pipeline.GeminiLLMService")
    def test_reset_conversation(
        self,
        mock_llm_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(gemini_api_key="gkey")
        pipeline = VoicePipeline(config)
        pipeline.reset_conversation()
        pipeline._llm.reset.assert_called_once()

    def test_process_segment_no_stt(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)

        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)

        segment = SpeechSegment(
            samples=np.zeros(8000, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            sample_rate=16_000,
        )
        pipeline._process_segment(segment)
        assert any(e.state == PipelineState.LISTENING for e in events)

    @patch("src.core.pipeline.ElevenLabsSpeechToTextService")
    def test_process_segment_empty_transcript(
        self,
        mock_stt_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(elevenlabs_api_key="ekey")
        pipeline = VoicePipeline(config)

        mock_stt_cls.return_value.transcribe.return_value = TranscriptionResult(text="")
        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)

        segment = SpeechSegment(
            samples=np.zeros(8000, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            sample_rate=16_000,
        )
        pipeline._process_segment(segment)
        assert events[-1].state == PipelineState.LISTENING

    @patch("src.core.pipeline.TTSService")
    @patch("src.core.pipeline.RAGService")
    @patch("src.core.pipeline.GeminiLLMService")
    @patch("src.core.pipeline.ElevenLabsSpeechToTextService")
    def test_full_process_segment(
        self,
        mock_stt_cls: MagicMock,
        mock_llm_cls: MagicMock,
        mock_rag_cls: MagicMock,
        mock_tts_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(
            gemini_api_key="gkey",
            elevenlabs_api_key="ekey",
        )
        pipeline = VoicePipeline(config)

        mock_stt_cls.return_value.transcribe.return_value = TranscriptionResult(text="Hello")
        mock_rag_cls.return_value.document_count = 0
        mock_llm_cls.return_value.generate.return_value = "Hi there!"

        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)

        segment = SpeechSegment(
            samples=np.zeros(8000, dtype=np.float32),
            start_time=0.0,
            end_time=0.5,
            sample_rate=16_000,
        )
        pipeline._process_segment(segment)

        states = [e.state for e in events]
        assert PipelineState.TRANSCRIBING in states
        assert PipelineState.THINKING in states
        assert PipelineState.SPEAKING in states
        assert PipelineState.LISTENING in states

        mock_llm_cls.return_value.generate.assert_called_once_with("Hello", context=None)
        mock_tts_cls.return_value.speak.assert_called_once_with("Hi there!")

    def test_stop_pipeline(
        self, mock_acc: MagicMock, mock_vad: MagicMock, mock_ns: MagicMock, mock_audio: MagicMock
    ) -> None:
        config = self._make_config()
        pipeline = VoicePipeline(config)
        mock_acc.return_value.flush.return_value = None

        pipeline.stop()
        assert pipeline.state == PipelineState.IDLE
        mock_audio.return_value.stop.assert_called_once()
