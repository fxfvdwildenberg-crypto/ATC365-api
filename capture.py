from __future__ import annotations

import mss
import numpy as np


class ScreenCapture:
    def __init__(self, monitor_index: int = 1):
        self.monitor_index = monitor_index
        self._sct = mss.mss()

    @property
    def monitors(self):
        # monitors[0] is the virtual desktop; real monitors start at 1.
        return self._sct.monitors[1:]

    def grab(self) -> np.ndarray:
        monitors = self._sct.monitors
        index = max(1, min(self.monitor_index, len(monitors) - 1))
        shot = self._sct.grab(monitors[index])
        frame = np.asarray(shot)
        return frame[:, :, :3].copy()  # BGRA -> BGR

    def close(self):
        self._sct.close()
