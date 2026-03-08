import noisereduce as nr
import numpy as np


class NoiseSuppressor:
    def __init__(
        self,
        sample_rate: int,
        enabled: bool = True,
        reduction_strength: float = 0.85,
    ) -> None:
        self.sample_rate = sample_rate
        self.enabled = enabled
        self.reduction_strength = reduction_strength
        self._min_process_samples = 64
        self._max_fft_size = 512

    def _resolve_stft_params(self, sample_count: int) -> tuple[int, int, int] | None:
        if sample_count < self._min_process_samples:
            return None

        n_fft = min(self._max_fft_size, sample_count)
        hop_length = max(1, n_fft // 4)
        return n_fft, n_fft, hop_length

    def process(self, samples: np.ndarray) -> np.ndarray:
        if not self.enabled or samples.size == 0:
            return samples

        stft_params = self._resolve_stft_params(int(samples.size))
        if stft_params is None:
            return np.asarray(samples, dtype=np.float32)

        n_fft, win_length, hop_length = stft_params

        reduced = nr.reduce_noise(
            y=samples,
            sr=self.sample_rate,
            stationary=True,
            prop_decrease=self.reduction_strength,
            n_fft=n_fft,
            win_length=win_length,
            hop_length=hop_length,
        )
        return np.asarray(reduced, dtype=np.float32)
