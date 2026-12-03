from __future__ import annotations

import statistics
from collections import deque

from src.models.audio import AudioFrame


class BargeInDetector:
    """Decides when the user talks over the assistant's reply.

    The mic hears the speaker too, so the bar for "the user is talking" sits above the
    reply's own echo: 2.5x the median level of the audible echo frames, and never below
    1.5x the VAD threshold. Feed it every mic frame while the reply plays.
    """

    ARM_ECHO_FRAMES = 10     # ~300 ms of audible echo before the bar is trusted
    ARM_ANY_FRAMES = 50      # ~1.5 s: arm anyway when there's no echo (headphones)
    HOLD_FRAMES = 4          # ~120 ms above the bar, so a click or echo spike can't cut the reply
    KEEP_FRAMES = 6          # opening frames handed back so the user's first words survive

    def __init__(self, vad_threshold: float) -> None:
        self._vad_threshold = vad_threshold
        self._echo: deque[float] = deque(maxlen=100)     # audible echo levels, ~3 s
        self._preroll: deque[AudioFrame] = deque(maxlen=10)
        self._frames = 0
        self._loud = 0
        self.fired = False

    def reset(self) -> None:
        self._echo.clear()
        self._preroll.clear()
        self._frames = 0
        self._loud = 0
        self.fired = False

    def push(self, frame: AudioFrame) -> bool:
        """True exactly once, on the frame where the user has clearly started talking."""
        self._frames += 1
        self._preroll.append(frame)
        rms = frame.rms
        audible = rms >= self._vad_threshold * 0.5

        # Not armed yet: the reply starts with padded silence and device latency, so a
        # median over those frames would put the bar at room-noise level.
        if len(self._echo) < self.ARM_ECHO_FRAMES and self._frames < self.ARM_ANY_FRAMES:
            if audible:
                self._echo.append(rms)
            return False

        floor = self._vad_threshold * 1.5
        if self._echo:
            floor = max(floor, statistics.median(self._echo) * 2.5)
        if rms > floor:
            self._loud += 1
        else:
            self._loud = 0
            if audible:
                self._echo.append(rms)  # only echo below the bar, so the user's voice never raises it

        if self._loud >= self.HOLD_FRAMES and not self.fired:
            self.fired = True
            return True
        return False

    def opening_frames(self) -> list[AudioFrame]:
        return list(self._preroll)[-self.KEEP_FRAMES:]
