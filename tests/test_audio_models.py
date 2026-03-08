import time

import numpy as np
import pytest

from src.models.audio import AudioFrame, SpeechSegment


class TestAudioFrame:
    def test_duration_ms(self) -> None:
        samples = np.zeros(480, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.duration_ms == pytest.approx(30.0)

    def test_duration_ms_different_rate(self) -> None:
        samples = np.zeros(1600, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.duration_ms == pytest.approx(100.0)

    def test_peak_with_signal(self) -> None:
        samples = np.array([0.0, 0.5, -0.8, 0.3], dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.peak == pytest.approx(0.8)

    def test_peak_with_empty(self) -> None:
        samples = np.array([], dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.peak == 0.0

    def test_rms_with_signal(self) -> None:
        samples = np.array([1.0, -1.0, 1.0, -1.0], dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.rms == pytest.approx(1.0)

    def test_rms_with_silence(self) -> None:
        samples = np.zeros(480, dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.rms == 0.0

    def test_rms_with_empty(self) -> None:
        samples = np.array([], dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.rms == 0.0

    def test_peak_negative_only(self) -> None:
        samples = np.array([-0.3, -0.7, -0.1], dtype=np.float32)
        frame = AudioFrame(samples=samples, captured_at=0.0, sample_rate=16_000)
        assert frame.peak == pytest.approx(0.7)


class TestSpeechSegment:
    def test_duration_ms(self) -> None:
        samples = np.zeros(16_000, dtype=np.float32)
        segment = SpeechSegment(
            samples=samples,
            start_time=1.0,
            end_time=2.0,
            sample_rate=16_000,
        )
        assert segment.duration_ms == pytest.approx(1000.0)

    def test_duration_ms_short(self) -> None:
        samples = np.zeros(4000, dtype=np.float32)
        segment = SpeechSegment(
            samples=samples,
            start_time=0.0,
            end_time=0.25,
            sample_rate=16_000,
        )
        assert segment.duration_ms == pytest.approx(250.0)

    def test_empty_segment(self) -> None:
        samples = np.array([], dtype=np.float32)
        segment = SpeechSegment(
            samples=samples,
            start_time=0.0,
            end_time=0.0,
            sample_rate=16_000,
        )
        assert segment.duration_ms == 0.0
