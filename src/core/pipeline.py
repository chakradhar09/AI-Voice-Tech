from __future__ import annotations

import logging
import statistics
import threading
from collections import deque
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty
from typing import Callable

import httpx

from src.core.config import AppConfig
from src.models.audio import AudioFrame, SpeechSegment
from src.services.audio_capture import AudioInputStream
from src.services.llm import SarvamLLMService
from src.services.noise_suppression import NoiseSuppressor
from src.services.rag import RAGService
from src.services.sarvam import TTS_LANGUAGES, close_clients, detect_text_language
from src.services.stt import SarvamSpeechToTextService
from src.services.tts import TTSService
from src.services.vad import EnergyVoiceActivityDetector, SpeechSegmentAccumulator

logger = logging.getLogger(__name__)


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


class VoicePipeline:
    """Full speech-to-speech pipeline orchestrator."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._state = PipelineState.IDLE
        self._running = False
        self._muted = False
        self._turn_id = 0  # bumped by interrupt(); a turn stops once it changes
        self._turn_lock = threading.Lock()  # one turn at a time, voice or typed
        self._listeners: list[Callable[[PipelineEvent], None]] = []
        self._level_counter = 0
        self._voice_language: str | None = None  # None = auto (reply in the user's language)

        # Audio capture
        self._audio_stream = AudioInputStream(
            sample_rate=config.sample_rate,
            channels=config.channels,
            frame_size=config.frame_size,
            device=config.mic_device,
        )

        # Noise suppression
        self._suppressor = NoiseSuppressor(
            sample_rate=config.sample_rate,
            enabled=config.enable_noise_suppression,
        )

        # VAD
        self._vad = EnergyVoiceActivityDetector(
            energy_threshold=config.vad_energy_threshold,
        )
        self._accumulator = SpeechSegmentAccumulator(
            sample_rate=config.sample_rate,
            silence_hangover_ms=config.silence_hangover_ms,
            min_speech_ms=config.min_speech_ms,
        )

        key = config.sarvam_api_key

        # STT
        self._stt: SarvamSpeechToTextService | None = None
        if key:
            self._stt = SarvamSpeechToTextService(api_key=key, model=config.stt_model)

        # LLM
        self._llm: SarvamLLMService | None = None
        if key:
            self._llm = SarvamLLMService(
                api_key=key,
                model=config.llm_model,
                system_instruction=config.system_instruction,
                max_response_chars=config.max_response_chars,
                max_history=config.max_conversation_history,
            )

        # RAG
        self._rag: RAGService | None = None
        if key:
            self._rag = RAGService(
                api_key=key,
                persist_dir=config.chroma_persist_dir,
                embedding_model=config.embedding_model,
                chunk_size=config.rag_chunk_size,
                chunk_overlap=config.rag_chunk_overlap,
                top_k=config.rag_top_k,
            )

        # TTS
        self._tts: TTSService | None = None
        if key:
            self._tts = TTSService(
                api_key=key,
                model=config.tts_model,
                speaker=config.tts_speaker,
            )

    @property
    def state(self) -> PipelineState:
        return self._state

    def add_listener(self, callback: Callable[[PipelineEvent], None]) -> None:
        self._listeners.append(callback)

    def _emit(self, state: PipelineState, **data: object) -> None:
        self._state = state
        event = PipelineEvent(state=state, data=data)
        for listener in self._listeners:
            try:
                listener(event)
            except Exception:
                pass

    def load_knowledge(self) -> int:
        """Load RAG knowledge base. Returns chunk count."""
        if self._rag is None:
            return 0
        return self._rag.load_documents(self._config.knowledge_dir)

    def start(self) -> None:
        """Start the pipeline loop (blocking)."""
        self._running = True
        try:
            self._audio_stream.start()
            self._emit(PipelineState.LISTENING)
            self._run_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self._running = False
            self._audio_stream.stop()
            close_clients()
            self._emit(PipelineState.IDLE)

    def stop(self) -> None:
        """Signal the loop to exit; start() cleans up on its own thread. Safe from any thread."""
        self._running = False
        if self._tts:
            self._tts.stop()

    def _start_turn(self, target: Callable[..., None], *args: object) -> bool:
        """Run one turn on a worker thread. False (and nothing runs) if a turn is in progress."""
        if not self._turn_lock.acquire(blocking=False):
            return False
        threading.Thread(target=self._run_turn, args=(target, *args), daemon=True).start()
        return True

    def _run_turn(self, target: Callable[..., None], *args: object) -> None:
        """Error boundary shared by voice and typed turns: one failure never kills the pipeline."""
        try:
            target(*args)
        except Exception as exc:
            logger.exception("Turn failed")
            self._emit(PipelineState.ERROR, error=_error_message(exc))
            self._emit(PipelineState.LISTENING)
        finally:
            self._turn_lock.release()

    def submit_text(self, text: str) -> bool:
        """Run a typed message as a turn. False if a turn is already running."""
        return self._start_turn(self.process_text_input, text)

    def _run_loop(self) -> None:
        was_playing = False
        loud_frames = 0
        barged = False
        echo: deque[float] = deque(maxlen=100)        # mic level during this reply (~3 s)
        preroll: deque[AudioFrame] = deque(maxlen=10)  # last ~300 ms, so barge-in words survive
        while self._running:
            try:
                frame = self._audio_stream.read(timeout=1.0)
            except Empty:
                continue

            # Broadcast audio level every ~5 frames for visualisation
            self._level_counter += 1
            if self._level_counter % 5 == 0:
                self._emit_level(frame.rms)

            # Skip processing when muted
            if self._muted:
                continue

            # While TTS plays, only watch for barge-in: the mic also hears the speaker,
            # so feeding these frames to VAD would make the bot answer itself.
            if self._tts and self._tts.is_playing:
                was_playing = True
                echo.append(frame.rms)
                preroll.append(frame)
                # The bar sits above this reply's own echo (median mic level while it plays),
                # so it works on headphones (low floor) and laptop speakers (higher floor).
                floor = max(self._config.vad_energy_threshold * 1.5, statistics.median(echo) * 2.5)
                # ~120 ms above the bar, so a click or an echo spike can't cut the reply.
                loud_frames = loud_frames + 1 if frame.rms > floor else 0
                if loud_frames == 4 and not barged:
                    barged = True
                    self._tts.stop()
                    self._emit(PipelineState.LISTENING, info="barge_in")
                continue
            loud_frames = 0
            if was_playing:
                was_playing = False
                self._accumulator.flush()
                echo.clear()
                if barged:
                    # The user is mid-sentence: keep their opening words and go on listening.
                    barged = False
                    for early in list(preroll)[-6:]:
                        self._accumulator.push(early, has_speech=True)
                    preroll.clear()
                else:
                    # Playback ended on its own: drop echo still buffered in the mic queue.
                    preroll.clear()
                    self._audio_stream.clear()
                    continue

            # VAD on the raw frame: per-frame noise reduction estimates noise from the same
            # 30 ms it cleans, so it strips ~85% of speech energy and hides speech from VAD.
            # Hysteresis: once a question has started, soft syllables at 40% of the
            # threshold keep it going, so quiet words don't end the turn early.
            has_speech = self._vad.is_speech(frame) or (
                self._accumulator.active and frame.rms >= self._config.vad_energy_threshold * 0.4
            )

            # Noise suppression (audio sent to STT only)
            frame.samples = self._suppressor.process(frame.samples)
            segment = self._accumulator.push(frame, has_speech=has_speech)

            if has_speech and self._state == PipelineState.LISTENING:
                self._emit(PipelineState.PROCESSING_AUDIO)

            # Off the audio thread, so this loop keeps reading frames (barge-in) during the turn.
            # ponytail: speech that ends while a turn is running is dropped, not queued.
            if segment is not None:
                self._start_turn(self._process_segment, segment)

    def _process_segment(self, segment: SpeechSegment) -> None:
        # STT
        if self._stt is None:
            self._emit(PipelineState.LISTENING)
            return

        self._emit(PipelineState.TRANSCRIBING, duration_ms=segment.duration_ms)
        transcript = self._stt.transcribe(segment)
        text = transcript.text

        if not text or not text.strip():
            self._emit(PipelineState.LISTENING)
            return

        # Saaras may detect a language Bulbul can't speak (e.g. Urdu); TTS then uses English.
        detected = transcript.language if transcript.language in TTS_LANGUAGES else "en-IN"
        self._emit(
            PipelineState.TRANSCRIBING,
            text=text,
            duration_seconds=transcript.duration_seconds,
            language=detected,
        )
        self._respond(text, detected)

    @property
    def voice_language(self) -> str | None:
        """Fixed reply language (BCP-47), or None to reply in the user's language."""
        return self._voice_language

    def set_voice_language(self, language: str | None) -> None:
        if language is not None and language not in TTS_LANGUAGES:
            raise ValueError(f"Unsupported voice language: {language}")
        self._voice_language = language

    def _respond(self, text: str, detected_language: str) -> None:
        """RAG -> LLM -> TTS for one user turn, shared by voice and typed input."""
        turn = self._turn_id
        reply_language = self._voice_language or detected_language

        context = ""
        if self._rag and self._rag.document_count > 0:
            context = self._rag.query(text)

        if self._llm is None:
            self._emit(PipelineState.LISTENING, transcript=text)
            return

        if turn != self._turn_id:
            return

        self._emit(PipelineState.THINKING, user_text=text)
        response = self._llm.generate(text, context=context or None, language=reply_language)

        if turn != self._turn_id:
            return

        self._emit(PipelineState.THINKING, response=response, language=reply_language)

        # ponytail: an interrupt landing between this check and speak() still plays; a
        # per-call stop token in TTSService closes that window if it shows up in practice.
        if self._tts and response and turn == self._turn_id:
            self._emit(PipelineState.SPEAKING, text=response, language=reply_language)
            self._tts.speak(response, language=reply_language)

        if turn == self._turn_id:
            self._emit(PipelineState.LISTENING)

    @property
    def muted(self) -> bool:
        return self._muted

    def mute(self) -> None:
        self._muted = True

    def unmute(self) -> None:
        self._muted = False

    def _emit_level(self, rms: float) -> None:
        """Emit a lightweight audio-level event (not a state change)."""
        for listener in self._listeners:
            try:
                listener(PipelineEvent(
                    state=self._state,
                    data={"audio_level": round(min(rms / 0.05, 1.0), 3)},
                ))
            except Exception:
                pass

    def interrupt(self) -> None:
        """Interrupt current response (stop TTS playback and pending work)."""
        self._turn_id += 1
        if self._tts:
            self._tts.stop()
        self._emit(PipelineState.LISTENING, info="interrupted")

    def process_text_input(self, text: str) -> None:
        """Process a text message as if it were transcribed speech."""
        if not text or not text.strip():
            return

        detected = detect_text_language(text)
        self._emit(PipelineState.TRANSCRIBING, text=text, source="text_input", language=detected)
        self._respond(text, detected)

    def reset_conversation(self) -> None:
        if self._llm:
            self._llm.reset()
