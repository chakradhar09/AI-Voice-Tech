from dataclasses import dataclass

import numpy as np


@dataclass(slots=True)
class AudioFrame:
    samples: np.ndarray
    captured_at: float
    sample_rate: int

    @property
    def duration_ms(self) -> float:
        return (len(self.samples) / self.sample_rate) * 1000

    @property
    def peak(self) -> float:
        return float(np.max(np.abs(self.samples))) if len(self.samples) else 0.0

    @property
    def rms(self) -> float:
        return float(np.sqrt(np.mean(np.square(self.samples)))) if len(self.samples) else 0.0


@dataclass(slots=True)
class SpeechSegment:
    samples: np.ndarray
    start_time: float
    end_time: float
    sample_rate: int

    @property
    def duration_ms(self) -> float:
        return (len(self.samples) / self.sample_rate) * 1000
