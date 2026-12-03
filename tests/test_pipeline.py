import threading
from queue import Empty
from unittest.mock import MagicMock, PropertyMock, patch

import httpx
import numpy as np
import pytest

from src.core.config import AppConfig
from src.core.pipeline import MIC_ERROR, PipelineEvent, PipelineState, VoicePipeline
from src.models.audio import AudioFrame, SpeechSegment
from src.models.transcription import TranscriptionResult

RATE = 16_000


def _segment() -> SpeechSegment:
    return SpeechSegment(samples=np.zeros(8000, dtype=np.float32), start_time=0.0, end_time=0.5, sample_rate=RATE)


def _frames(levels: list[float]) -> list[AudioFrame]:
    return [AudioFrame(samples=np.full(480, lv, dtype=np.float32), captured_at=i * 0.03, sample_rate=RATE)
            for i, lv in enumerate(levels)]


class Harness:
    """A pipeline with mocked mic and services, real VAD, accumulator and barge-in."""

    def __init__(self, **config: object) -> None:
        self.audio = MagicMock()
        self.stt, self.llm, self.rag, self.tts = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        self.rag.query.return_value = ""
        self.llm.generate.return_value = "reply"
        self.tts.is_playing = False
        self.pipeline = VoicePipeline(
            AppConfig(sarvam_api_key=None, **config),
            audio_stream=self.audio, stt=self.stt, llm=self.llm, rag=self.rag, tts=self.tts,
        )
        self.events: list[PipelineEvent] = []
        self.levels: list[PipelineEvent] = []
        self.pipeline.add_listener(self.events.append)
        self.pipeline.add_level_listener(self.levels.append)

    @property
    def states(self) -> list[PipelineState]:
        return [e.state for e in self.events]

    def run_loop(self, frames: list[AudioFrame], on_frame=None) -> None:
        """Feed frames through _run_loop; on_frame(i) runs before frame i is read."""
        queue = list(frames)
        count = [0]

        def read(timeout: float) -> AudioFrame:
            if not queue:
                self.pipeline._running = False
                raise Empty
            if on_frame:
                on_frame(count[0])
            count[0] += 1
            return queue.pop(0)

        self.audio.read.side_effect = read
        self.pipeline._running = True
        self.pipeline._run_loop()


# ── Construction and lifecycle ──

def test_services_built_only_with_a_key() -> None:
    with patch("src.core.pipeline.AudioInputStream"):
        bare = VoicePipeline(AppConfig(sarvam_api_key=None))
        assert (bare._stt, bare._llm, bare._rag, bare._tts) == (None, None, None, None)
        assert bare.state == PipelineState.IDLE
        with patch("src.core.pipeline.SarvamSpeechToTextService"), patch("src.core.pipeline.SarvamLLMService"), \
                patch("src.core.pipeline.RAGService"), patch("src.core.pipeline.TTSService"):
            full = VoicePipeline(AppConfig(sarvam_api_key="skey"))
    assert None not in (full._stt, full._llm, full._rag, full._tts)


def test_stop_ends_the_loop_and_cleans_up() -> None:
    h = Harness()

    def read(timeout: float) -> AudioFrame:
        h.pipeline.stop()  # e.g. from the FastAPI lifespan thread
        raise Empty

    h.audio.read.side_effect = read
    with patch("src.core.pipeline.close_clients") as close:
        h.pipeline.start()
    assert h.pipeline.state == PipelineState.IDLE
    h.audio.stop.assert_called_once()
    close.assert_called_once()


def test_missing_microphone_is_reported_not_silent() -> None:
    h = Harness()
    h.audio.start.side_effect = OSError("no such device")
    with patch("src.core.pipeline.close_clients") as close:
        h.pipeline.start()
    assert h.pipeline.mic_error == MIC_ERROR
    assert h.states == [PipelineState.ERROR]
    assert h.events[0].data["error"] == MIC_ERROR
    close.assert_not_called()  # typed questions still need the HTTP clients

    # A typed turn still works, and ends showing the mic error again, not "Listening".
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello")
    h.tts.speak.assert_called_once()
    assert h.states[-1] == PipelineState.ERROR and h.events[-1].data["error"] == MIC_ERROR


def test_knowledge_failure_keeps_the_old_index() -> None:
    h = Harness()
    h.rag.load_documents.side_effect = httpx.ConnectError("offline")
    h.rag.document_count = 7
    assert h.pipeline.load_knowledge() == 7


# ── Turns ──

def test_voice_turn_runs_stt_search_llm_tts() -> None:
    h = Harness()
    h.stt.transcribe.return_value = TranscriptionResult(text="Hello")
    h.rag.query.return_value = "ctx"
    h.pipeline._process_segment(h.pipeline._turn_id, _segment())

    assert h.states == [PipelineState.TRANSCRIBING, PipelineState.TRANSCRIBING, PipelineState.THINKING,
                        PipelineState.THINKING, PipelineState.SPEAKING, PipelineState.LISTENING]
    # STT returned no language: reply and voice default to English.
    h.llm.generate.assert_called_once_with("Hello", context="ctx", language="en-IN", remember=False)
    h.llm.remember.assert_called_once_with("Hello", "reply")
    assert h.tts.speak.call_args.args == ("reply",)
    assert h.tts.speak.call_args.kwargs["language"] == "en-IN"


def test_empty_transcript_goes_back_to_listening() -> None:
    h = Harness()
    h.stt.transcribe.return_value = TranscriptionResult(text="")
    h.pipeline._process_segment(h.pipeline._turn_id, _segment())
    assert h.states[-1] == PipelineState.LISTENING
    h.llm.generate.assert_not_called()


def test_noise_suppression_runs_once_per_segment_when_enabled() -> None:
    h = Harness(enable_noise_suppression=True)
    h.pipeline._suppressor = MagicMock()
    h.pipeline._suppressor.process.return_value = np.ones(8000, dtype=np.float32)
    h.stt.transcribe.return_value = TranscriptionResult(text="")
    h.pipeline._process_segment(h.pipeline._turn_id, _segment())
    h.pipeline._suppressor.process.assert_called_once()
    assert h.stt.transcribe.call_args.args[0].samples[0] == 1.0


def test_search_failure_answers_without_context() -> None:
    h = Harness()
    h.rag.query.side_effect = httpx.HTTPStatusError(
        "429", request=httpx.Request("POST", "https://x"), response=httpx.Response(429))
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello")
    assert h.llm.generate.call_args.kwargs["context"] is None
    assert PipelineState.ERROR not in h.states


def test_reply_language_auto_and_fixed() -> None:
    h = Harness()
    speak = h.tts.speak

    def voice(text: str, language: str | None) -> None:
        h.stt.transcribe.return_value = TranscriptionResult(text=text, language=language)
        h.pipeline._process_segment(h.pipeline._turn_id, _segment())

    voice("నమస్తే", "te-IN")
    assert speak.call_args.kwargs["language"] == "te-IN"
    voice("x", "ur-IN")  # a language Bulbul can't speak -> English
    assert speak.call_args.kwargs["language"] == "en-IN"
    h.pipeline.process_text_input(h.pipeline._turn_id, "नमस्ते, आप कैसे हैं?")
    assert speak.call_args.kwargs["language"] == "hi-IN"

    h.pipeline.set_voice_language("ta-IN")
    voice("hello", "en-IN")
    assert speak.call_args.kwargs["language"] == "ta-IN"
    assert h.llm.generate.call_args.kwargs["language"] == "ta-IN"
    with pytest.raises(ValueError):
        h.pipeline.set_voice_language("xx-XX")


def test_failed_turn_emits_error_and_frees_the_slot() -> None:
    h = Harness()
    request = httpx.Request("POST", "https://api.sarvam.ai/speech-to-text")
    h.stt.transcribe.side_effect = httpx.HTTPStatusError("429", request=request, response=httpx.Response(429, request=request))
    turn = h.pipeline._turn_id
    h.pipeline._active_turn = turn  # as _start_turn does
    h.pipeline._run_turn(turn, h.pipeline._process_segment, _segment())

    assert h.states[-2:] == [PipelineState.ERROR, PipelineState.LISTENING]
    assert "busy" in h.events[-2].data["error"] and "sarvam.ai" not in h.events[-2].data["error"]
    assert h.pipeline._active_turn is None


def test_one_turn_at_a_time() -> None:
    h = Harness()
    release, done = threading.Event(), threading.Event()

    def slow(*args: object, **kwargs: object) -> str:
        release.wait(2.0)
        raise httpx.ReadTimeout("timed out")

    h.llm.generate.side_effect = slow
    h.pipeline.add_listener(lambda e: e.state == PipelineState.ERROR and done.set())
    assert h.pipeline.submit_text("first") is True
    assert h.pipeline.submit_text("second") is False
    release.set()
    assert done.wait(2.0)
    assert "too long" in next(e for e in h.events if e.state == PipelineState.ERROR).data["error"]


def test_stop_frees_the_pipeline_while_the_llm_is_still_running() -> None:
    h = Harness()
    started, release = threading.Event(), threading.Event()

    def slow(*args: object, **kwargs: object) -> str:
        started.set()
        release.wait(2.0)
        return "stale reply"

    h.llm.generate.side_effect = slow
    assert h.pipeline.submit_text("first") is True
    assert started.wait(2.0)
    h.pipeline.interrupt()
    assert h.states[-1] == PipelineState.LISTENING

    h.llm.generate.side_effect = None
    done = threading.Event()
    h.pipeline.add_listener(lambda e: e.data.get("response") == "reply" and done.set())
    assert h.pipeline.submit_text("second") is True  # not "busy"
    assert done.wait(2.0)
    release.set()
    for _ in range(100):
        if h.pipeline._active_turn is None:
            break
        threading.Event().wait(0.01)
    # The stale reply never reached history, the screen or the speaker.
    assert [c.args for c in h.llm.remember.call_args_list] == [("second", "reply")]
    assert all(e.data.get("response") != "stale reply" for e in h.events)


def test_cancel_turn_never_touches_the_sound_device() -> None:
    h = Harness()
    h.pipeline._state = PipelineState.SPEAKING
    h.pipeline.cancel_turn()
    h.tts.stop.assert_not_called()  # the server runs stop_audio() off its event loop
    assert h.events[-1].data == {"info": "interrupted"}
    h.pipeline.stop_audio()
    h.tts.stop.assert_called_once()


def test_interrupt_while_thinking_skips_tts() -> None:
    h = Harness()

    def generate(*args: object, **kwargs: object) -> str:
        h.pipeline.interrupt()
        return "reply"

    h.llm.generate.side_effect = generate
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello")
    h.tts.speak.assert_not_called()
    h.llm.remember.assert_not_called()

    h.llm.generate.side_effect = None
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello again")
    h.tts.speak.assert_called_once()


def test_interrupt_during_transcription_drops_the_turn() -> None:
    h = Harness()

    def transcribe(segment: SpeechSegment) -> TranscriptionResult:
        h.pipeline.interrupt()
        return TranscriptionResult(text="hello")

    h.stt.transcribe.side_effect = transcribe
    h.pipeline._process_segment(h.pipeline._turn_id, _segment())
    h.llm.generate.assert_not_called()


def test_tts_is_told_when_the_turn_is_cancelled() -> None:
    h = Harness()
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello")
    cancelled = h.tts.speak.call_args.kwargs["cancelled"]
    assert cancelled() is False
    h.pipeline.interrupt()
    assert cancelled() is True


def test_reset_during_a_turn_keeps_its_reply_out_of_history() -> None:
    h = Harness()

    def generate(*args: object, **kwargs: object) -> str:
        h.pipeline.reset_conversation()
        return "reply"

    h.llm.generate.side_effect = generate
    h.pipeline.process_text_input(h.pipeline._turn_id, "hello")
    h.llm.reset.assert_called_once()
    h.llm.remember.assert_not_called()
    h.tts.speak.assert_not_called()


# ── The audio loop (real VAD, accumulator and barge-in) ──

def test_question_becomes_one_turn() -> None:
    h = Harness()
    h.pipeline._state = PipelineState.LISTENING
    with patch.object(h.pipeline, "_start_turn", return_value=True) as start:
        h.run_loop(_frames([0.001] * 3 + [0.05] * 20 + [0.001] * 40))
    start.assert_called_once()
    segment = start.call_args.args[1]
    assert segment.duration_ms == pytest.approx(600)
    assert PipelineState.PROCESSING_AUDIO in h.states


def test_click_is_not_a_turn_and_status_recovers() -> None:
    h = Harness()
    h.pipeline._state = PipelineState.LISTENING
    with patch.object(h.pipeline, "_start_turn") as start:
        h.run_loop(_frames([0.001] * 3 + [0.2] + [0.001] * 40))
    start.assert_not_called()
    assert h.states == [PipelineState.PROCESSING_AUDIO, PipelineState.LISTENING]


def test_speech_while_busy_is_dropped_and_status_recovers() -> None:
    h = Harness()
    h.pipeline._state = PipelineState.LISTENING
    with patch.object(h.pipeline, "_start_turn", return_value=False):
        h.run_loop(_frames([0.05] * 20 + [0.001] * 40))
    assert h.states[-1] == PipelineState.LISTENING


def test_soft_syllable_keeps_question_going() -> None:
    h = Harness()
    thr = h.pipeline._config.vad_energy_threshold
    with patch.object(h.pipeline, "_start_turn", return_value=True) as start:
        # Loud, then soft (half the threshold) for longer than the 800 ms hangover, then quiet.
        h.run_loop(_frames([0.05] * 10 + [thr * 0.5] * 40 + [0.001] * 40))
    start.assert_called_once()
    assert start.call_args.args[1].duration_ms == pytest.approx(1500)


def test_mute_mid_question_drops_it() -> None:
    h = Harness()
    h.pipeline._state = PipelineState.LISTENING

    def on_frame(i: int) -> None:
        if i == 10:
            h.pipeline.mute()
        if i == 20:
            h.pipeline.unmute()

    with patch.object(h.pipeline, "_start_turn") as start:
        h.run_loop(_frames([0.05] * 15 + [0.001] * 50), on_frame)
    start.assert_not_called()  # the half question never comes back after unmute
    assert h.states[-1] == PipelineState.LISTENING


def test_levels_are_sparse_and_silent_while_muted() -> None:
    h = Harness()
    h.run_loop(_frames([0.01] * 50))
    assert len(h.levels) == 1  # a steady level is sent once, not 10 times
    h.levels.clear()
    h.pipeline.mute()
    h.run_loop(_frames([0.04, 0.0] * 25))
    assert h.levels == []
    assert all(e.state != PipelineState.PROCESSING_AUDIO for e in h.events)


def _playback(h: Harness, levels: list[float]) -> None:
    playing = [True] * len(levels) + [False]
    type(h.tts).is_playing = PropertyMock(side_effect=lambda: playing.pop(0) if playing else False)
    with patch.object(h.pipeline, "_start_turn", return_value=True):
        h.run_loop(_frames(levels + [0.001]))


def test_echo_after_silent_lead_in_never_barges_in() -> None:
    h = Harness()
    _playback(h, [0.001] * 5 + [0.03] * 30)  # padded silence, then laptop-speaker echo
    h.tts.stop.assert_not_called()
    h.audio.clear.assert_called_once()  # buffered echo dropped when playback ended
    assert PipelineState.PROCESSING_AUDIO not in h.states


def test_barge_in_over_echo_keeps_opening_words() -> None:
    h = Harness()
    _playback(h, [0.001] * 5 + [0.01] * 10 + [0.2] * 4)
    h.tts.stop.assert_called_once()
    assert h.events[0].data == {"info": "barge_in"}
    h.audio.clear.assert_not_called()  # the user's next words stay in the queue
    assert h.pipeline._accumulator.active  # opening frames handed to the accumulator
