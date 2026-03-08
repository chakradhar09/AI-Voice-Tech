from __future__ import annotations

import threading
from io import BytesIO
from typing import Iterator

import numpy as np
import sounddevice as sd
from elevenlabs import ElevenLabs


class TTSService:
    def __init__(
        self,
        api_key: str,
        voice_id: str = "JBFqnCBsd6RMkjVDRZzb",
        model_id: str = "eleven_flash_v2_5",
        output_sample_rate: int = 24_000,
    ) -> None:
        self._client = ElevenLabs(api_key=api_key)
        self._voice_id = voice_id
        self._model_id = model_id
        self._output_sample_rate = output_sample_rate
        self._playback_lock = threading.Lock()
        self._is_playing = False
        self._stop_flag = threading.Event()

    @property
    def is_playing(self) -> bool:
        return self._is_playing

    def speak(self, text: str) -> None:
        """Generate TTS audio and play it through speakers (blocking)."""
        if not text.strip():
            return

        self._stop_flag.clear()
        audio_bytes = b"".join(self._generate_audio_chunks(text))

        if self._stop_flag.is_set() or not audio_bytes:
            return

        self._play_audio_bytes(audio_bytes)

    def speak_streamed(self, text: str) -> None:
        """Generate and play TTS audio with streaming (lower latency)."""
        if not text.strip():
            return

        self._stop_flag.clear()
        buffer = BytesIO()

        for chunk in self._generate_audio_chunks(text):
            if self._stop_flag.is_set():
                return
            buffer.write(chunk)

        audio_bytes = buffer.getvalue()
        if audio_bytes:
            self._play_audio_bytes(audio_bytes)

    def stop(self) -> None:
        """Signal to stop current playback."""
        self._stop_flag.set()

    def _generate_audio_chunks(self, text: str) -> Iterator[bytes]:
        response = self._client.text_to_speech.convert(
            text=text,
            voice_id=self._voice_id,
            model_id=self._model_id,
            output_format="mp3_44100_128",
        )
        for chunk in response:
            if isinstance(chunk, bytes):
                yield chunk

    def _play_audio_bytes(self, audio_bytes: bytes) -> None:
        """Decode mp3 bytes and play via sounddevice."""
        import soundfile as sf

        audio_buffer = BytesIO(audio_bytes)
        try:
            data, sr = sf.read(audio_buffer, dtype="float32")
        except Exception:
            return

        if self._stop_flag.is_set():
            return

        with self._playback_lock:
            self._is_playing = True
            try:
                sd.play(data, samplerate=sr)
                sd.wait()
            finally:
                self._is_playing = False

    def speak_async(self, text: str) -> threading.Thread:
        """Play TTS in a background thread. Returns the thread handle."""
        thread = threading.Thread(target=self.speak, args=(text,), daemon=True)
        thread.start()
        return thread
