from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.models.audio import AudioFrame, SpeechSegment


class EnergyVoiceActivityDetector:
    def __init__(self, energy_threshold: float) -> None:
        self.energy_threshold = energy_threshold

    def is_speech(self, frame: AudioFrame) -> bool:
        return frame.rms >= self.energy_threshold


@dataclass(slots=True)
class SpeechSegmentAccumulator:
    sample_rate: int
    silence_hangover_ms: int
    min_speech_ms: int
    max_speech_ms: int = 30_000  # Sarvam's REST STT limit; also caps memory if noise keeps a turn open
    _frames: list[np.ndarray] = field(default_factory=list)
    _speech_end: int = 0  # frames up to and including the last speech frame
    _speech_frames: int = 0  # frames classified as speech (pauses inside the question excluded)
    _speech_started_at: float | None = None
    _last_speech_at: float | None = None

    @property
    def active(self) -> bool:
        return bool(self._frames)

    def push(self, frame: AudioFrame, has_speech: bool) -> SpeechSegment | None:
        if has_speech:
            if self._speech_started_at is None:
                self._speech_started_at = frame.captured_at
            self._last_speech_at = frame.captured_at
            self._frames.append(frame.samples)
            self._speech_end = len(self._frames)
            self._speech_frames += 1
            frame_ms = len(frame.samples) / self.sample_rate * 1000
            if round((frame.captured_at - self._speech_started_at) * 1000 + frame_ms) >= self.max_speech_ms:
                return self._finish()
            return None

        if not self._frames or self._last_speech_at is None:
            return None

        if (frame.captured_at - self._last_speech_at) * 1000 < self.silence_hangover_ms:
            self._frames.append(frame.samples)  # a pause inside the question
            return None
        return self._finish()

    def flush(self) -> SpeechSegment | None:
        return self._finish() if self._frames else None

    def _finish(self) -> SpeechSegment | None:
        """Close the segment; None if the speech itself was too short (a click, a cough)."""
        frames, end = self._frames[: self._speech_end], self._last_speech_at
        started, speech_frames = self._speech_started_at, self._speech_frames
        frame_ms = len(frames[-1]) / self.sample_rate * 1000 if frames else 0.0
        self._frames = []
        self._speech_end = 0
        self._speech_frames = 0
        self._speech_started_at = None
        self._last_speech_at = None
        if not frames or started is None or end is None:
            return None
        # Speech actually heard, not the span: two clicks 240 ms apart are still 60 ms of speech.
        if speech_frames * frame_ms < self.min_speech_ms:
            return None
        return SpeechSegment(
            samples=np.concatenate(frames),
            start_time=started,
            end_time=end,
            sample_rate=self.sample_rate,
        )
