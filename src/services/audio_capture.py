from __future__ import annotations

import queue
import sys
import time
from typing import Any

import numpy as np
import sounddevice as sd

from src.models.audio import AudioFrame


class AudioInputStream:
    def __init__(
        self,
        sample_rate: int,
        channels: int,
        frame_size: int,
        device: str | int | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.frame_size = frame_size
        self.device = device
        self._queue: queue.Queue[AudioFrame] = queue.Queue(maxsize=512)
        self._stream: sd.InputStream | None = None

    @staticmethod
    def list_input_devices() -> list[dict[str, Any]]:
        devices = sd.query_devices()
        return [
            {
                "index": index,
                "name": device["name"],
                "max_input_channels": device["max_input_channels"],
                "default_samplerate": device["default_samplerate"],
            }
            for index, device in enumerate(devices)
            if device["max_input_channels"] > 0
        ]

    def _callback(self, indata: np.ndarray, frames: int, time_info: Any, status: sd.CallbackFlags) -> None:
        if status:
            print(f"Audio status: {status}", file=sys.stderr)

        mono = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        frame = AudioFrame(samples=mono.astype(np.float32), captured_at=time.time(), sample_rate=self.sample_rate)

        try:
            self._queue.put_nowait(frame)
        except queue.Full:
            self._drop_oldest_frame()
            self._queue.put_nowait(frame)

    def _drop_oldest_frame(self) -> None:
        try:
            self._queue.get_nowait()
        except queue.Empty:
            return

    def start(self) -> None:
        if self._stream is not None:
            return

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._callback,
            blocksize=self.frame_size,
            device=self.device,
        )
        self._stream.start()

    def read(self, timeout: float = 1.0) -> AudioFrame:
        return self._queue.get(timeout=timeout)

    def clear(self) -> None:
        """Drop all buffered frames."""
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return

    def stop(self) -> None:
        if self._stream is None:
            return

        self._stream.stop()
        self._stream.close()
        self._stream = None
