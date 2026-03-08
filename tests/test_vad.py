import time

import numpy as np
import pytest

from src.models.audio import AudioFrame, SpeechSegment
from src.services.vad import EnergyVoiceActivityDetector, SpeechSegmentAccumulator


class TestEnergyVoiceActivityDetector:
    def test_detects_speech_above_threshold(self) -> None:
        vad = EnergyVoiceActivityDetector(energy_threshold=0.01)
        samples = np.full(480, 0.1, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert vad.is_speech(frame) is True

    def test_rejects_silence_below_threshold(self) -> None:
        vad = EnergyVoiceActivityDetector(energy_threshold=0.01)
        samples = np.full(480, 0.001, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert vad.is_speech(frame) is False

    def test_zero_samples_no_speech(self) -> None:
        vad = EnergyVoiceActivityDetector(energy_threshold=0.01)
        samples = np.zeros(480, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert vad.is_speech(frame) is False

    def test_exact_threshold_is_speech(self) -> None:
        vad = EnergyVoiceActivityDetector(energy_threshold=0.05)
        # RMS of uniform 0.05 array is 0.05 -- equals threshold
        samples = np.full(480, 0.05, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert vad.is_speech(frame) is True


class TestSpeechSegmentAccumulator:
    def _make_frame(
        self, amplitude: float, captured_at: float, sample_rate: int = 16_000, size: int = 480
    ) -> AudioFrame:
        samples = np.full(size, amplitude, dtype=np.float32)
        return AudioFrame(samples=samples, captured_at=captured_at, sample_rate=sample_rate)

    def test_accumulates_speech_frames(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=500,
            min_speech_ms=100,
        )
        t = 0.0
        for _ in range(5):
            result = acc.push(self._make_frame(0.1, t), has_speech=True)
            assert result is None
            t += 0.03

    def test_emits_segment_after_silence_hangover(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=200,
            min_speech_ms=50,
        )
        # Push speech frames
        for i in range(5):
            acc.push(self._make_frame(0.1, i * 0.03), has_speech=True)

        # Push silence after hangover
        silence_time = 0.15 + 0.25  # well past 200ms hangover
        result = acc.push(self._make_frame(0.0, silence_time), has_speech=False)
        assert result is not None
        assert isinstance(result, SpeechSegment)
        assert result.duration_ms > 0

    def test_silence_within_hangover_keeps_accumulating(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=500,
            min_speech_ms=50,
        )
        acc.push(self._make_frame(0.1, 0.0), has_speech=True)
        # Silence within hangover period
        result = acc.push(self._make_frame(0.0, 0.1), has_speech=False)
        assert result is None

    def test_short_segment_discarded(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=100,
            min_speech_ms=500,
        )
        # Single very short speech frame
        acc.push(self._make_frame(0.1, 0.0), has_speech=True)
        # Silence well past hangover
        result = acc.push(self._make_frame(0.0, 1.0), has_speech=False)
        # Segment too short (30ms < 500ms min), should be discarded
        assert result is None

    def test_flush_returns_segment(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=500,
            min_speech_ms=50,
        )
        for i in range(10):
            acc.push(self._make_frame(0.1, i * 0.03), has_speech=True)

        result = acc.flush()
        assert result is not None
        assert result.duration_ms > 0

    def test_flush_empty_returns_none(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=500,
            min_speech_ms=50,
        )
        assert acc.flush() is None

    def test_reset_after_segment_emitted(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=100,
            min_speech_ms=50,
        )
        for i in range(5):
            acc.push(self._make_frame(0.1, i * 0.03), has_speech=True)
        acc.push(self._make_frame(0.0, 1.0), has_speech=False)

        # After emitting, flush should return None
        assert acc.flush() is None

    def test_no_speech_frames_silence_ignored(self) -> None:
        acc = SpeechSegmentAccumulator(
            sample_rate=16_000,
            silence_hangover_ms=500,
            min_speech_ms=50,
        )
        result = acc.push(self._make_frame(0.0, 0.0), has_speech=False)
        assert result is None
