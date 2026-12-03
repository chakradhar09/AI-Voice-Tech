from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty
from typing import Callable

import httpx

from src.core.barge_in import BargeInDetector
from src.core.config import AppConfig
from src.models.audio import SpeechSegment
from src.services.audio_capture import AudioInputStream
from src.services.llm import SarvamLLMService
from src.services.noise_suppression import NoiseSuppressor
from src.services.rag import RAGService
from src.services.sarvam import TTS_LANGUAGES, close_clients, detect_text_language
from src.services.stt import SarvamSpeechToTextService
from src.services.tts import TTSService
from src.services.vad import EnergyVoiceActivityDetector, SpeechSegmentAccumulator

logger = logging.getLogger(__name__)

MIC_ERROR = "Couldn't open the microphone. Check MIC_DEVICE in .env and restart the voice server."


def _error_message(exc: Exception) -> str:
    """Short user-safe text for a failed turn: no stack trace, URL or key."""
    if isinstance(exc, httpx.TimeoutException):
        return "The speech service took too long to respond. Please try again."
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 429:
        return "The speech service is busy right now. Please try again in a moment."
    return "Something went wrong with that request. Please try again."


class PipelineState(str, Enum):
    IDLE = "idle"
    LISTENING = "listening"
    PROCESSING_AUDIO = "processing_audio"
    TRANSCRIBING = "transcribing"
    THINKING = "thinking"
    SPEAKING = "speaking"
    ERROR = "error"


@dataclass(slots=True)
class PipelineEvent:
    state: PipelineState
    data: dict[str, object] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)


Listener = Callable[[PipelineEvent], None]


class VoicePipeline:
    """Full speech-to-speech pipeline orchestrator.

    Services can be passed in (tests, other front ends); otherwise they're built from config.
    """

    def __init__(
        self,
        config: AppConfig,
        *,
        audio_stream: AudioInputStream | None = None,
        stt: SarvamSpeechToTextService | None = None,
        llm: SarvamLLMService | None = None,
        rag: RAGService | None = None,
        tts: TTSService | None = None,
    ) -> None:
        self._config = config
        self._state = PipelineState.IDLE
        self._running = False
        self._muted = False
        self.mic_error: str | None = None
        # Each turn carries the _turn_id it started under. interrupt() and reset bump it, so a
        # stale turn drops its results and a new turn can start without waiting for it.
        self._turn_id = 0
        self._active_turn: int | None = None
        self._turn_guard = threading.Lock()
        self._listeners: list[Listener] = []
        self._level_listeners: list[Listener] = []
        self._level_counter = 0
        self._last_level = -1.0
        self._voice_language: str | None = None  # None = auto (reply in the user's language)

        self._audio_stream = audio_stream or AudioInputStream(
            sample_rate=config.sample_rate,
            channels=config.channels,
            frame_size=config.frame_size,
            device=config.mic_device,
        )
        self._suppressor = NoiseSuppressor(
            sample_rate=config.sample_rate,
            enabled=config.enable_noise_suppression,
        )
        self._vad = EnergyVoiceActivityDetector(energy_threshold=config.vad_energy_threshold)
        self._accumulator = SpeechSegmentAccumulator(
            sample_rate=config.sample_rate,
            silence_hangover_ms=config.silence_hangover_ms,
            min_speech_ms=config.min_speech_ms,
            max_speech_ms=config.max_speech_ms,
        )
        self._barge_in = BargeInDetector(config.vad_energy_threshold)

        key = config.sarvam_api_key
        if key:
            stt = stt or SarvamSpeechToTextService(api_key=key, model=config.stt_model)
            llm = llm or SarvamLLMService(
                api_key=key,
                model=config.llm_model,
                system_instruction=config.system_instruction,
                max_response_chars=config.max_response_chars,
                max_history=config.max_conversation_history,
            )
            rag = rag or RAGService(
                api_key=key,
                persist_dir=config.chroma_persist_dir,
                embedding_model=config.embedding_model,
                chunk_size=config.rag_chunk_size,
                chunk_overlap=config.rag_chunk_overlap,
                top_k=config.rag_top_k,
            )
            tts = tts or TTSService(api_key=key, model=config.tts_model, speaker=config.tts_speaker)
        self._stt, self._llm, self._rag, self._tts = stt, llm, rag, tts

    # ── Events ──

    @property
    def state(self) -> PipelineState:
        return self._state

    def add_listener(self, callback: Listener) -> None:
        """State changes (turns, errors, mute). See add_level_listener for mic levels."""
        self._listeners.append(callback)

    def add_level_listener(self, callback: Listener) -> None:
        """Mic level for visualisation, a few times a second; never a state change."""
        self._level_listeners.append(callback)

    @staticmethod
    def _notify(listeners: list[Listener], event: PipelineEvent) -> None:
        for listener in listeners:
            try:
                listener(event)
            except Exception:
                logger.exception("Pipeline listener failed")

    def _emit(self, state: PipelineState, **data: object) -> None:
        self._state = state
        self._notify(self._listeners, PipelineEvent(state=state, data=data))

    def _emit_level(self, rms: float) -> None:
        level = round(min(rms / 0.05, 1.0), 3)
        if abs(level - self._last_level) < 0.02:
            return  # nothing visible changed; skip the message
        self._last_level = level
        self._notify(self._level_listeners, PipelineEvent(state=self._state, data={"audio_level": level}))

    # ── Lifecycle ──

    def load_knowledge(self) -> int:
        """Load the RAG knowledge base. Returns the chunk count; a failure keeps the old index."""
        if self._rag is None:
            return 0
        try:
            return self._rag.load_documents(self._config.knowledge_dir)
        except Exception:
            logger.exception("Couldn't index the knowledge folder; using the existing index")
            return self._rag.document_count

    def start(self) -> None:
        """Start the pipeline loop (blocking)."""
        self._running = True
        try:
            try:
                self._audio_stream.start()
            except Exception:
                logger.exception("Couldn't open the microphone")
                self.mic_error = MIC_ERROR
                self._emit(PipelineState.ERROR, error=MIC_ERROR)
                return  # typed questions still work, so the HTTP clients stay open
            self.mic_error = None
            self._emit(PipelineState.LISTENING)
            self._run_loop()
            close_clients()
            self._emit(PipelineState.IDLE)
        except KeyboardInterrupt:
            close_clients()
        finally:
            self._running = False
            self._audio_stream.stop()

    def stop(self) -> None:
        """Signal the loop to exit; start() cleans up on its own thread. Safe from any thread."""
        self._running = False
        if self._tts:
            self._tts.stop()

    # ── Turns ──

    def _current(self, turn: int) -> bool:
        return turn == self._turn_id

    def _start_turn(self, target: Callable[..., None], *args: object) -> bool:
        """Run one turn on a worker thread. False (and nothing runs) if a live turn is running."""
        with self._turn_guard:
            if self._active_turn == self._turn_id:
                return False
            turn = self._active_turn = self._turn_id
        threading.Thread(target=self._run_turn, args=(turn, target, *args), daemon=True).start()
        return True

    def _run_turn(self, turn: int, target: Callable[..., None], *args: object) -> None:
        """Error boundary shared by voice and typed turns: one failure never kills the pipeline."""
        try:
            target(turn, *args)
        except Exception as exc:
            logger.exception("Turn failed")
            if self._current(turn):
                self._emit(PipelineState.ERROR, error=_error_message(exc))
                self._ready()
        finally:
            with self._turn_guard:
                if self._active_turn == turn:
                    self._active_turn = None

    def submit_text(self, text: str) -> bool:
        """Run a typed message as a turn. False if a turn is already running."""
        return self._start_turn(self.process_text_input, text)

    def _run_loop(self) -> None:
        was_playing = False
        while self._running:
            try:
                frame = self._audio_stream.read(timeout=1.0)
            except Empty:
                continue

            if self._muted:
                if self._accumulator.active:
                    self._accumulator.flush()  # drop half a question; don't send it on unmute
                    self._back_to_listening()
                continue

            self._level_counter += 1
            if self._level_counter % 5 == 0:
                self._emit_level(frame.rms)

            # While TTS plays, only watch for barge-in: the mic also hears the speaker,
            # so feeding these frames to VAD would make the bot answer itself.
            if self._tts and self._tts.is_playing:
                was_playing = True
                if self._barge_in.push(frame):
                    self._tts.stop()
                    self._emit(PipelineState.LISTENING, info="barge_in")
                continue
            if was_playing:
                was_playing = False
                self._accumulator.flush()
                if self._barge_in.fired:
                    # The user is mid-sentence: keep their opening words and go on listening.
                    for early in self._barge_in.opening_frames():
                        self._accumulator.push(early, has_speech=True)
                    self._barge_in.reset()
                else:
                    # Playback ended on its own: drop echo still buffered in the mic queue.
                    self._barge_in.reset()
                    self._audio_stream.clear()
                    continue

            # VAD on the raw frame. Hysteresis: once a question has started, soft syllables
            # at 40% of the threshold keep it going, so quiet words don't end the turn early.
            was_active = self._accumulator.active
            has_speech = self._vad.is_speech(frame) or (
                was_active and frame.rms >= self._config.vad_energy_threshold * 0.4
            )
            segment = self._accumulator.push(frame, has_speech=has_speech)

            if has_speech and self._state == PipelineState.LISTENING:
                self._emit(PipelineState.PROCESSING_AUDIO)

            if was_active and not self._accumulator.active:
                # Off the audio thread, so this loop keeps reading frames (barge-in) during the turn.
                # ponytail: speech that ends while a turn is running is dropped, not queued.
                if segment is None or not self._start_turn(self._process_segment, segment):
                    self._back_to_listening()

    def _ready(self, **data: object) -> None:
        """End of a turn: back to Listening, or keep showing the mic error if the mic never opened."""
        if self.mic_error:
            self._emit(PipelineState.ERROR, error=self.mic_error)
        else:
            self._emit(PipelineState.LISTENING, **data)

    def _back_to_listening(self) -> None:
        """Speech started but became no turn (too short, muted, busy): leave "Hearing you"."""
        if self._state == PipelineState.PROCESSING_AUDIO:
            self._emit(PipelineState.LISTENING)

    def _process_segment(self, turn: int, segment: SpeechSegment) -> None:
        if self._stt is None:
            self._ready()
            return

        self._emit(PipelineState.TRANSCRIBING, duration_ms=segment.duration_ms)
        if self._config.enable_noise_suppression:
            # Whole segment at once: per-frame suppression estimated noise from the speech itself.
            segment.samples = self._suppressor.process(segment.samples)
        transcript = self._stt.transcribe(segment)
        if not self._current(turn):
            return
        text = transcript.text
        if not text:
            self._ready()
            return

        # Saaras may detect a language Bulbul can't speak (e.g. Urdu); the reply then uses English.
        detected = transcript.language if transcript.language in TTS_LANGUAGES else "en-IN"
        self._emit(
            PipelineState.TRANSCRIBING,
            text=text,
            duration_seconds=transcript.duration_seconds,
            language=detected,
        )
        self._respond(turn, text, detected)

    def process_text_input(self, turn: int, text: str) -> None:
        """Process a typed message as if it were transcribed speech."""
        if not text or not text.strip():
            return
        detected = detect_text_language(text)
        self._emit(PipelineState.TRANSCRIBING, text=text, source="text_input", language=detected)
        self._respond(turn, text, detected)

    def _search(self, text: str) -> str:
        """Knowledge context for the question; a search failure answers without it."""
        if self._rag is None:
            return ""
        try:
            return self._rag.query(text)
        except Exception:
            logger.exception("Knowledge search failed; answering without it")
            return ""

    def _respond(self, turn: int, text: str, detected_language: str) -> None:
        """RAG -> LLM -> TTS for one user turn, shared by voice and typed input."""
        reply_language = self._voice_language or detected_language
        context = self._search(text)

        if self._llm is None:
            if self._current(turn):
                self._ready(transcript=text)
            return
        if not self._current(turn):
            return

        self._emit(PipelineState.THINKING, user_text=text)
        response = self._llm.generate(text, context=context or None, language=reply_language, remember=False)

        with self._turn_guard:
            if not self._current(turn):
                return  # interrupted or reset: the reply never happened, so history skips it
            self._llm.remember(text, response)

        self._emit(PipelineState.THINKING, response=response, language=reply_language)
        if self._tts and response:
            self._emit(PipelineState.SPEAKING, text=response, language=reply_language)
            self._tts.speak(response, language=reply_language, cancelled=lambda: not self._current(turn))

        if self._current(turn):
            self._ready()

    # ── Controls ──

    @property
    def voice_language(self) -> str | None:
        """Fixed reply language (BCP-47), or None to reply in the user's language."""
        return self._voice_language

    def set_voice_language(self, language: str | None) -> None:
        if language is not None and language not in TTS_LANGUAGES:
            raise ValueError(f"Unsupported voice language: {language}")
        self._voice_language = language

    @property
    def muted(self) -> bool:
        return self._muted

    def mute(self) -> None:
        self._muted = True

    def unmute(self) -> None:
        self._muted = False

    def cancel_turn(self) -> None:
        """Cancel the current turn without touching the sound device (cheap, never blocks).
        A cancelled reply that hasn't started playing never will; call stop_audio() to cut
        one that is playing."""
        busy = self._state in (PipelineState.TRANSCRIBING, PipelineState.THINKING, PipelineState.SPEAKING)
        with self._turn_guard:
            self._turn_id += 1
        if busy:
            self._ready(info="interrupted")

    def stop_audio(self) -> None:
        """Cut playback now. sd.stop() can block for a moment, so servers call it off their event loop."""
        if self._tts:
            self._tts.stop()

    def interrupt(self) -> None:
        """Stop the reply and drop pending work. A new turn can start right away."""
        self.cancel_turn()
        self.stop_audio()

    def reset_conversation(self) -> None:
        """Forget the conversation. A turn in flight is cancelled so its reply can't come back.
        Call stop_audio() as well to cut a reply that is playing."""
        self.cancel_turn()
        if self._llm:
            self._llm.reset()
