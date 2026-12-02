from queue import Empty
from unittest.mock import MagicMock, patch, PropertyMock
import threading

import httpx
import numpy as np
import pytest

from src.core.config import AppConfig
from src.core.pipeline import PipelineEvent, PipelineState, VoicePipeline
from src.models.audio import AudioFrame, SpeechSegment
from src.models.transcription import TranscriptionResult


def _segment() -> SpeechSegment:
    return SpeechSegment(samples=np.zeros(8000, dtype=np.float32), start_time=0.0, end_time=0.5, sample_rate=16_000)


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
            "sarvam_api_key": None,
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
    @patch("src.core.pipeline.SarvamLLMService")
    @patch("src.core.pipeline.SarvamSpeechToTextService")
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
            sarvam_api_key="skey",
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

    @patch("src.core.pipeline.SarvamLLMService")
    def test_reset_conversation(
        self,
        mock_llm_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(sarvam_api_key="skey")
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

    @patch("src.core.pipeline.SarvamSpeechToTextService")
    def test_process_segment_empty_transcript(
        self,
        mock_stt_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        config = self._make_config(sarvam_api_key="skey")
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
    @patch("src.core.pipeline.SarvamLLMService")
    @patch("src.core.pipeline.SarvamSpeechToTextService")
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
            sarvam_api_key="skey",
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

        # STT returned no language: reply and voice default to English.
        mock_llm_cls.return_value.generate.assert_called_once_with("Hello", context=None, language="en-IN")
        mock_tts_cls.return_value.speak.assert_called_once_with("Hi there!", language="en-IN")

    @patch("src.core.pipeline.TTSService")
    @patch("src.core.pipeline.RAGService")
    @patch("src.core.pipeline.SarvamLLMService")
    @patch("src.core.pipeline.SarvamSpeechToTextService")
    def test_reply_language_auto_and_fixed(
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
        pipeline = VoicePipeline(self._make_config(sarvam_api_key="skey"))
        mock_rag_cls.return_value.document_count = 0
        mock_llm_cls.return_value.generate.return_value = "reply"
        speak = mock_tts_cls.return_value.speak
        segment = SpeechSegment(
            samples=np.zeros(8000, dtype=np.float32), start_time=0.0, end_time=0.5, sample_rate=16_000
        )

        # Auto: speech detected as Telugu -> Telugu voice
        mock_stt_cls.return_value.transcribe.return_value = TranscriptionResult(text="నమస్తే", language="te-IN")
        pipeline._process_segment(segment)
        assert speak.call_args.kwargs["language"] == "te-IN"

        # Auto: language Bulbul can't speak -> English
        mock_stt_cls.return_value.transcribe.return_value = TranscriptionResult(text="x", language="ur-IN")
        pipeline._process_segment(segment)
        assert speak.call_args.kwargs["language"] == "en-IN"

        # Auto: typed Hindi detected from script
        pipeline.process_text_input("नमस्ते, आप कैसे हैं?")
        assert speak.call_args.kwargs["language"] == "hi-IN"

        # Fixed: user picked Tamil -> Tamil reply whatever they spoke
        pipeline.set_voice_language("ta-IN")
        mock_stt_cls.return_value.transcribe.return_value = TranscriptionResult(text="hello", language="en-IN")
        pipeline._process_segment(segment)
        assert speak.call_args.kwargs["language"] == "ta-IN"
        assert mock_llm_cls.return_value.generate.call_args.kwargs["language"] == "ta-IN"

        with pytest.raises(ValueError):
            pipeline.set_voice_language("xx-XX")

    @patch("src.core.pipeline.close_clients")
    def test_stop_pipeline(
        self,
        mock_close: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config())

        def read(timeout: float) -> AudioFrame:
            pipeline.stop()  # e.g. from the FastAPI lifespan thread
            raise Empty

        mock_audio.return_value.read.side_effect = read
        pipeline.start()  # returns once stop() is signalled

        assert pipeline.state == PipelineState.IDLE
        mock_audio.return_value.stop.assert_called_once()
        mock_close.assert_called_once()
        mock_acc.return_value.flush.assert_not_called()  # stop() no longer runs a final turn

    @patch("src.core.pipeline.SarvamSpeechToTextService")
    def test_failed_turn_emits_error_and_recovers(
        self,
        mock_stt_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config(sarvam_api_key="skey"))
        request = httpx.Request("POST", "https://api.sarvam.ai/speech-to-text")
        mock_stt_cls.return_value.transcribe.side_effect = httpx.HTTPStatusError(
            "429", request=request, response=httpx.Response(429, request=request)
        )
        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)

        assert pipeline._turn_lock.acquire(blocking=False)  # as _start_turn does
        pipeline._run_turn(pipeline._process_segment, _segment())

        assert [e.state for e in events[-2:]] == [PipelineState.ERROR, PipelineState.LISTENING]
        assert "busy" in events[-2].data["error"] and "sarvam.ai" not in events[-2].data["error"]
        assert pipeline._turn_lock.acquire(blocking=False)  # lock released for the next turn

    @patch("src.core.pipeline.TTSService")
    @patch("src.core.pipeline.RAGService")
    @patch("src.core.pipeline.SarvamLLMService")
    def test_typed_turn_error_and_busy(
        self,
        mock_llm_cls: MagicMock,
        mock_rag_cls: MagicMock,
        mock_tts_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config(sarvam_api_key="skey"))
        mock_rag_cls.return_value.document_count = 0
        release = threading.Event()

        def slow_fail(*args: object, **kwargs: object) -> str:
            release.wait(2.0)
            raise httpx.ReadTimeout("timed out")

        mock_llm_cls.return_value.generate.side_effect = slow_fail
        done = threading.Event()
        events: list[PipelineEvent] = []
        pipeline.add_listener(events.append)
        pipeline.add_listener(lambda e: e.state == PipelineState.ERROR and done.set())

        assert pipeline.submit_text("first") is True
        assert pipeline.submit_text("second") is False  # one turn at a time
        release.set()
        assert done.wait(2.0)
        assert "too long" in next(e for e in events if e.state == PipelineState.ERROR).data["error"]
        mock_llm_cls.return_value.generate.assert_called_once()

    @patch("src.core.pipeline.TTSService")
    @patch("src.core.pipeline.RAGService")
    @patch("src.core.pipeline.SarvamLLMService")
    def test_interrupt_while_thinking_skips_tts(
        self,
        mock_llm_cls: MagicMock,
        mock_rag_cls: MagicMock,
        mock_tts_cls: MagicMock,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config(sarvam_api_key="skey"))
        mock_rag_cls.return_value.document_count = 0

        def generate(*args: object, **kwargs: object) -> str:
            pipeline.interrupt()  # user hits Interrupt while the LLM is running
            return "reply"

        mock_llm_cls.return_value.generate.side_effect = generate
        pipeline.process_text_input("hello")
        mock_tts_cls.return_value.speak.assert_not_called()

        # The next turn is not affected by the earlier interrupt.
        mock_llm_cls.return_value.generate.side_effect = None
        mock_llm_cls.return_value.generate.return_value = "reply"
        pipeline.process_text_input("hello again")
        mock_tts_cls.return_value.speak.assert_called_once()

    def _run_playback(self, mock_tts_cls, mock_acc, mock_audio, levels):
        """Feed one frame per level while TTS plays, then one frame after it stops."""
        pipeline = VoicePipeline(self._make_config(sarvam_api_key="skey"))
        tts = mock_tts_cls.return_value
        playing = [True] * len(levels) + [False]
        type(tts).is_playing = PropertyMock(side_effect=lambda: playing.pop(0) if playing else False)
        frames = [AudioFrame(samples=np.full(480, lv, dtype=np.float32), captured_at=0.0, sample_rate=16_000)
                  for lv in levels + [0.001]]

        def read(timeout: float) -> AudioFrame:
            if frames:
                return frames.pop(0)
            pipeline._running = False
            raise Empty

        mock_audio.return_value.read.side_effect = read
        mock_acc.return_value.push.return_value = None
        pipeline._running = True
        pipeline._run_loop()
        return tts

    @patch("src.core.pipeline.TTSService")
    def test_echo_alone_never_barges_in(self, mock_tts_cls, mock_acc, mock_vad, mock_ns, mock_audio) -> None:
        # Laptop speakers: steady echo well above the VAD threshold, no user voice.
        tts = self._run_playback(mock_tts_cls, mock_acc, mock_audio, [0.03] * 20)

        tts.stop.assert_not_called()
        mock_acc.return_value.flush.assert_called_once()  # reset when playback ended
        mock_audio.return_value.clear.assert_called_once()  # buffered echo dropped
        pushed = [c for c in mock_acc.return_value.push.call_args_list if c.kwargs.get("has_speech")]
        assert not pushed  # echo never reached the accumulator as speech

    @patch("src.core.pipeline.TTSService")
    def test_barge_in_over_echo_keeps_opening_words(self, mock_tts_cls, mock_acc, mock_vad, mock_ns, mock_audio) -> None:
        # Echo at 0.01, then the user talks over it at 0.2 for ~120 ms.
        tts = self._run_playback(mock_tts_cls, mock_acc, mock_audio, [0.01] * 10 + [0.2] * 4)

        tts.stop.assert_called_once()
        mock_audio.return_value.clear.assert_not_called()  # user's next words stay in the queue
        kept = [c for c in mock_acc.return_value.push.call_args_list if c.kwargs.get("has_speech")]
        assert len(kept) >= 4  # the loud opening frames were handed to the accumulator

    def test_vad_sees_raw_frame_not_suppressed(
        self,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config())
        speech = AudioFrame(samples=np.full(480, 0.05, dtype=np.float32), captured_at=0.0, sample_rate=16_000)
        mock_ns.return_value.process.return_value = np.zeros(480, dtype=np.float32)  # suppressor guts the frame
        seen: list[float] = []
        mock_vad.return_value.is_speech.side_effect = lambda f: seen.append(f.rms) or True
        frames = [speech]

        def read(timeout: float) -> AudioFrame:
            if frames:
                return frames.pop()
            pipeline._running = False
            raise Empty

        mock_audio.return_value.read.side_effect = read
        mock_acc.return_value.push.return_value = None
        pipeline._running = True
        pipeline._run_loop()

        assert seen and seen[0] > 0.04  # VAD judged the raw speech, not the suppressed copy

    def test_soft_syllable_keeps_question_going(
        self,
        mock_acc: MagicMock,
        mock_vad: MagicMock,
        mock_ns: MagicMock,
        mock_audio: MagicMock,
    ) -> None:
        pipeline = VoicePipeline(self._make_config())
        thr = pipeline._config.vad_energy_threshold
        soft = AudioFrame(samples=np.full(480, thr * 0.5, dtype=np.float32), captured_at=0.0, sample_rate=16_000)
        mock_vad.return_value.is_speech.return_value = False  # below the start threshold
        mock_acc.return_value.active = True  # but a question is already under way
        mock_acc.return_value.push.return_value = None
        frames = [soft]

        def read(timeout: float) -> AudioFrame:
            if frames:
                return frames.pop()
            pipeline._running = False
            raise Empty

        mock_audio.return_value.read.side_effect = read
        pipeline._running = True
        pipeline._run_loop()

        assert mock_acc.return_value.push.call_args.kwargs["has_speech"] is True
