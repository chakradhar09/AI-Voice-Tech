import unittest
from unittest.mock import patch

import numpy as np

from src.services.noise_suppression import NoiseSuppressor


class NoiseSuppressorTests(unittest.TestCase):
    def test_short_frames_bypass_noise_reduction(self) -> None:
        suppressor = NoiseSuppressor(sample_rate=16_000)
        samples = np.ones(32, dtype=np.float32)

        with patch("src.services.noise_suppression.nr.reduce_noise") as reduce_noise:
            result = suppressor.process(samples)

        reduce_noise.assert_not_called()
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, samples)

    def test_live_frame_uses_safe_stft_params(self) -> None:
        suppressor = NoiseSuppressor(sample_rate=16_000)
        samples = np.ones(480, dtype=np.float32)

        with patch(
            "src.services.noise_suppression.nr.reduce_noise",
            return_value=samples,
        ) as reduce_noise:
            result = suppressor.process(samples)

        reduce_noise.assert_called_once()
        _, kwargs = reduce_noise.call_args
        self.assertEqual(kwargs["n_fft"], 480)
        self.assertEqual(kwargs["win_length"], 480)
        self.assertEqual(kwargs["hop_length"], 120)
        self.assertEqual(result.dtype, np.float32)
        np.testing.assert_array_equal(result, samples)


if __name__ == "__main__":
    unittest.main()
