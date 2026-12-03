import numpy as np

from src.core.barge_in import BargeInDetector
from src.models.audio import AudioFrame

THRESHOLD = 0.008


def _feed(levels: list[float]) -> tuple[BargeInDetector, list[int]]:
    """Feed one frame per level; return the detector and the frame indexes where it fired."""
    detector = BargeInDetector(THRESHOLD)
    fired = []
    for i, level in enumerate(levels):
        frame = AudioFrame(samples=np.full(480, level, dtype=np.float32), captured_at=i * 0.03, sample_rate=16_000)
        if detector.push(frame):
            fired.append(i)
    return detector, fired


def test_echo_after_silent_lead_in_never_fires() -> None:
    # Laptop speakers: the reply starts with ~150 ms of padded silence plus device latency,
    # then steady echo well above the VAD threshold. No user voice at all.
    for lead_in in (5, 15, 40):
        _, fired = _feed([0.001] * lead_in + [0.03] * 60)
        assert fired == [], lead_in


def test_user_talking_over_echo_fires_once_and_keeps_opening_words() -> None:
    detector, fired = _feed([0.001] * 5 + [0.01] * 10 + [0.2] * 8)
    assert fired == [18]  # 4th loud frame
    opening = detector.opening_frames()
    assert len(opening) == BargeInDetector.KEEP_FRAMES
    assert opening[-1].rms > 0.1


def test_short_spike_does_not_fire() -> None:
    _, fired = _feed([0.01] * 12 + [0.3] * 3 + [0.01] * 10)
    assert fired == []


def test_headphones_no_echo_arms_after_a_while() -> None:
    _, fired = _feed([0.001] * 50 + [0.05] * 4)
    assert fired == [53]


def test_user_voice_does_not_raise_the_bar() -> None:
    # A long interruption at a level just above the bar keeps counting as loud.
    detector, fired = _feed([0.01] * 10 + [0.03] * 30)
    assert fired == [13]


def test_reset_clears_everything() -> None:
    detector, _ = _feed([0.01] * 10 + [0.2] * 4)
    assert detector.fired
    detector.reset()
    assert not detector.fired and detector.opening_frames() == []


def test_syllable_peaks_in_the_reply_never_fire() -> None:
    # Speech echo is bursty: quiet gaps between syllables, peaks 3x the gaps.
    pattern = [0.006, 0.006, 0.018, 0.018, 0.018, 0.006]
    _, fired = _feed([0.001] * 5 + pattern * 20)
    assert fired == []


def test_reply_getting_louder_raises_the_bar() -> None:
    # The reply's echo steps up in short bursts; each burst joins the echo, so none fires.
    _, fired = _feed([0.01] * 12 + ([0.03] * 3 + [0.01] * 2) * 12 + [0.03] * 10)
    assert fired == []
