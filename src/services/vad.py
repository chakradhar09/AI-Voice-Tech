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
    _speech_frames: list[np.ndarray] = field(default_factory=list)
    _speech_started_at: float | None = None
    _last_speech_at: float | None = None

    @property
    def active(self) -> bool:
        return bool(self._speech_frames)

    def push(self, frame: AudioFrame, has_speech: bool) -> SpeechSegment | None:
        if has_speech:
            self._append_speech(frame)
            return None

        if not self._speech_frames or self._last_speech_at is None or self._speech_started_at is None:
            return None

        silence_ms = (frame.captured_at - self._last_speech_at) * 1000
        if silence_ms < self.silence_hangover_ms:
            self._speech_frames.append(frame.samples)
            return None

        segment = self._build_segment(end_time=self._last_speech_at)
        self._reset()
        return segment

    def flush(self) -> SpeechSegment | None:
        if not self._speech_frames or self._speech_started_at is None or self._last_speech_at is None:
            return None

        segment = self._build_segment(end_time=self._last_speech_at)
        self._reset()
        return segment

    def _append_speech(self, frame: AudioFrame) -> None:
        if self._speech_started_at is None:
            self._speech_started_at = frame.captured_at
        self._last_speech_at = frame.captured_at
        self._speech_frames.append(frame.samples)

    def _build_segment(self, end_time: float) -> SpeechSegment | None:
        samples = np.concatenate(self._speech_frames) if self._speech_frames else np.array([], dtype=np.float32)
        segment = SpeechSegment(
            samples=samples,
            start_time=self._speech_started_at or end_time,
            end_time=end_time,
            sample_rate=self.sample_rate,
        )
        return segment if segment.duration_ms >= self.min_speech_ms else None

    def _reset(self) -> None:
        self._speech_frames.clear()
        self._speech_started_at = None
        self._last_speech_at = None
