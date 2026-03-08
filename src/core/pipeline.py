from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from queue import Empty
from typing import Callable

from src.core.config import AppConfig
from src.models.audio import SpeechSegment
from src.services.audio_capture import AudioInputStream
from src.services.llm import GeminiLLMService
from src.services.noise_suppression import NoiseSuppressor
from src.services.rag import RAGService
from src.services.stt import ElevenLabsSpeechToTextService
from src.services.tts import TTSService
from src.services.vad import EnergyVoiceActivityDetector, SpeechSegmentAccumulator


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
        self._interrupted = False
        self._listeners: list[Callable[[PipelineEvent], None]] = []
        self._tts_thread: threading.Thread | None = None
        self._level_counter = 0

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

        # STT
        self._stt: ElevenLabsSpeechToTextService | None = None
        if config.elevenlabs_api_key:
            self._stt = ElevenLabsSpeechToTextService(api_key=config.elevenlabs_api_key)

        # LLM
        self._llm: GeminiLLMService | None = None
        if config.gemini_api_key:
            self._llm = GeminiLLMService(
                api_key=config.gemini_api_key,
                model=config.gemini_model,
                system_instruction=config.system_instruction,
                max_response_chars=config.max_response_chars,
            )

        # RAG
        self._rag: RAGService | None = None
        if config.gemini_api_key:
            self._rag = RAGService(
                api_key=config.gemini_api_key,
                persist_dir=config.chroma_persist_dir,
                embedding_model=config.embedding_model,
                chunk_size=config.rag_chunk_size,
                chunk_overlap=config.rag_chunk_overlap,
                top_k=config.rag_top_k,
            )

        # TTS
        self._tts: TTSService | None = None
        if config.elevenlabs_api_key:
            self._tts = TTSService(
                api_key=config.elevenlabs_api_key,
                voice_id=config.elevenlabs_voice_id,
                model_id=config.tts_model_id,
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
        self._audio_stream.start()
        self._emit(PipelineState.LISTENING)

        try:
            self._run_loop()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()

    def stop(self) -> None:
        """Stop the pipeline."""
        self._running = False
        if self._tts:
            self._tts.stop()
        final_segment = self._accumulator.flush()
        if final_segment:
            self._process_segment(final_segment)
        self._audio_stream.stop()
        self._emit(PipelineState.IDLE)

    def _run_loop(self) -> None:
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

            # Barge-in: if user speaks while TTS is playing, stop TTS
            if self._tts and self._tts.is_playing:
                raw_rms = frame.rms
                if raw_rms > self._config.vad_energy_threshold * 2:
                    self._tts.stop()
                    self._emit(PipelineState.LISTENING, info="barge_in")

            # Noise suppression
            cleaned = self._suppressor.process(frame.samples)
            frame.samples = cleaned

            # VAD
            has_speech = self._vad.is_speech(frame)
            segment = self._accumulator.push(frame, has_speech=has_speech)

            if has_speech and self._state == PipelineState.LISTENING:
                self._emit(PipelineState.PROCESSING_AUDIO)

            if segment is not None:
                self._process_segment(segment)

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

        self._emit(
            PipelineState.TRANSCRIBING,
            text=text,
            duration_seconds=transcript.duration_seconds,
        )

        # RAG context retrieval
        context = ""
        if self._rag and self._rag.document_count > 0:
            context = self._rag.query(text)

        # LLM
        if self._llm is None:
            self._emit(PipelineState.LISTENING, transcript=text)
            return

        self._emit(PipelineState.THINKING, user_text=text)
        response = self._llm.generate(text, context=context or None)

        if self._interrupted:
            return

        self._emit(PipelineState.THINKING, response=response)

        # TTS
        if self._tts and response:
            self._emit(PipelineState.SPEAKING, text=response)
            self._tts.speak(response)

        if not self._interrupted:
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
        self._interrupted = True
        if self._tts:
            self._tts.stop()
        self._emit(PipelineState.LISTENING, info="interrupted")
        self._interrupted = False

    def process_text_input(self, text: str) -> None:
        """Process a text message as if it were transcribed speech."""
        if not text or not text.strip():
            return

        self._interrupted = False
        self._emit(PipelineState.TRANSCRIBING, text=text, source="text_input")

        context = ""
        if self._rag and self._rag.document_count > 0:
            context = self._rag.query(text)

        if self._llm is None:
            self._emit(PipelineState.LISTENING, transcript=text)
            return

        if self._interrupted:
            return

        self._emit(PipelineState.THINKING, user_text=text)
        response = self._llm.generate(text, context=context or None)

        if self._interrupted:
            return

        self._emit(PipelineState.THINKING, response=response)

        if self._tts and response:
            self._emit(PipelineState.SPEAKING, text=response)
            self._tts.speak(response)

        if not self._interrupted:
            self._emit(PipelineState.LISTENING)

    def reset_conversation(self) -> None:
        if self._llm:
            self._llm.reset()
