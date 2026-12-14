"""Shared fakes for the serving tests (Phase 6)."""

from __future__ import annotations

import io
import threading
import time

import numpy as np
from PIL import Image

W, H = 1280, 720


def _jpeg(w: int = W, h: int = H, seed: int = 0) -> bytes:
    rng = np.random.default_rng(seed)
    buf = io.BytesIO()
    Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(buf, format="JPEG")
    return buf.getvalue()


class FakeModel:
    """Two cars and a person (raw scores .9 / .3 / .02), depth 20 m everywhere.
    Each call can shift the boxes (a moving scene); counts overlapping calls."""

    def __init__(self, shift: float = 0.0, delay: float = 0.0):
        self.shift, self.delay, self.calls, self.active, self.max_active = shift, delay, 0, 0, 0
        self._m = threading.Lock()

    def __call__(self, img: np.ndarray) -> dict[str, np.ndarray]:
        with self._m:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        time.sleep(self.delay)
        dx = self.shift * self.calls
        self.calls += 1
        with self._m:
            self.active -= 1
        h, w = img.shape[1:]
        return {"boxes": np.array([[100 + dx, 200, 300 + dx, 400], [600, 300, 700, 380],
                                   [50, 50, 60, 70]], np.float32),
                "scores": np.array([0.9, 0.3, 0.02], np.float32),
                "labels": np.array([1, 1, 4]),
                "depth": np.full((h // 4, w // 4), 20.0, np.float32)}
