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
        acc = SpeechSegmentAccumulator(sample_rate=16_000, silence_hangover_ms=800, min_speech_ms=250)
        # One 30 ms click, then silence frame by frame through the whole hangover.
        acc.push(self._make_frame(0.1, 0.0), has_speech=True)
        results = [acc.push(self._make_frame(0.0, i * 0.03), has_speech=False) for i in range(1, 30)]
        # The pause frames must not count as speech: 30 ms is below the 250 ms minimum.
        assert results == [None] * 29
        assert not acc.active

    def test_segment_drops_trailing_pause(self) -> None:
        acc = SpeechSegmentAccumulator(sample_rate=16_000, silence_hangover_ms=300, min_speech_ms=50)
        for i in range(10):
            acc.push(self._make_frame(0.1, i * 0.03), has_speech=True)
        segment = None
        for i in range(10, 30):
            segment = segment or acc.push(self._make_frame(0.0, i * 0.03), has_speech=False)
        assert segment is not None
        assert segment.duration_ms == pytest.approx(300)  # 10 speech frames, no pause frames

    def test_pause_inside_question_is_kept(self) -> None:
        acc = SpeechSegmentAccumulator(sample_rate=16_000, silence_hangover_ms=800, min_speech_ms=50)
        frames = [(0.1, True)] * 5 + [(0.0, False)] * 5 + [(0.1, True)] * 5
        for i, (amp, speech) in enumerate(frames):
            acc.push(self._make_frame(amp, i * 0.03), has_speech=speech)
        segment = acc.flush()
        assert segment is not None and segment.duration_ms == pytest.approx(450)

    def test_max_length_closes_a_turn_that_never_ends(self) -> None:
        # A fan just above the hysteresis level keeps has_speech true forever.
        acc = SpeechSegmentAccumulator(sample_rate=16_000, silence_hangover_ms=800, min_speech_ms=50, max_speech_ms=3000)
        segments = [acc.push(self._make_frame(0.01, i * 0.03), has_speech=True) for i in range(200)]
        closed = [s for s in segments if s is not None]
        assert closed and closed[0].duration_ms == pytest.approx(3000)  # never over the cap
        assert segments.index(closed[0]) == 99

    def test_two_clicks_are_not_a_question(self) -> None:
        # 240 ms apart: the span passes 250 ms, but only 60 ms was heard as speech.
        acc = SpeechSegmentAccumulator(sample_rate=16_000, silence_hangover_ms=800, min_speech_ms=250)
        acc.push(self._make_frame(0.2, 0.0), has_speech=True)
        for i in range(1, 8):
            acc.push(self._make_frame(0.0, i * 0.03), has_speech=False)
        acc.push(self._make_frame(0.2, 0.24), has_speech=True)
        results = [acc.push(self._make_frame(0.0, 0.24 + i * 0.03), has_speech=False) for i in range(1, 30)]
        assert results == [None] * 29 and not acc.active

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
