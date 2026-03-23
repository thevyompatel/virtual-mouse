"""Utility helpers for geometry, smoothing, and timing."""

from __future__ import annotations

import math
import time
from collections import deque
from typing import Deque, Tuple

import numpy as np

import config


Point = Tuple[float, float]
MutableHistory = Deque[Tuple[float, float]]


def distance(p1: Point, p2: Point) -> float:
    """Return Euclidean distance between two 2D points."""
    return float(math.hypot(p2[0] - p1[0], p2[1] - p1[1]))


def smooth_coords(history: MutableHistory, point: Point) -> Tuple[int, int]:
    """Append a point to history and return moving-average smoothed coordinates."""
    history.append(point)
    mean_x = float(np.mean([p[0] for p in history]))
    mean_y = float(np.mean([p[1] for p in history]))
    return int(mean_x), int(mean_y)


def map_to_screen(x: int, y: int, fw: int, fh: int) -> Tuple[int, int]:
    """Map frame coordinates to monitor coordinates with edge reduction and clamping."""
    reduction = config.FRAME_REDUCTION
    clamped_x = int(np.clip(x, reduction, fw - reduction))
    clamped_y = int(np.clip(y, reduction, fh - reduction))

    sx = int(np.interp(clamped_x, [reduction, fw - reduction], [0, config.SCREEN_WIDTH]))
    sy = int(np.interp(clamped_y, [reduction, fh - reduction], [0, config.SCREEN_HEIGHT]))

    sx = int(np.clip(sx, 0, config.SCREEN_WIDTH - 1))
    sy = int(np.clip(sy, 0, config.SCREEN_HEIGHT - 1))
    return sx, sy


class FPSCounter:
    """Track frames-per-second and latest per-frame latency in milliseconds."""

    def __init__(self) -> None:
        """Initialize timing state."""
        self._prev = time.perf_counter()
        self.fps: float = 0.0
        self.latency_ms: float = 0.0

    def tick(self) -> Tuple[float, float]:
        """Update metrics and return the latest (fps, latency_ms)."""
        now = time.perf_counter()
        dt = now - self._prev
        self._prev = now

        if dt > 0.0:
            self.fps = 1.0 / dt
            self.latency_ms = dt * 1000.0
        else:
            self.fps = 0.0
            self.latency_ms = 0.0

        return self.fps, self.latency_ms


class FrameCooldown:
    """Simple frame-based cooldown used to prevent click spam."""

    def __init__(self, frames: int) -> None:
        """Create a cooldown timer in frame units."""
        self._frames = max(0, frames)
        self._remaining = 0

    def tick(self) -> None:
        """Advance cooldown by one frame."""
        if self._remaining > 0:
            self._remaining -= 1

    def ready(self) -> bool:
        """Return True when action can fire."""
        return self._remaining == 0

    def trigger(self) -> None:
        """Start the cooldown period."""
        self._remaining = self._frames


class HoldTimer:
    """Timer that becomes active after a condition is held for a duration."""

    def __init__(self, seconds: float) -> None:
        """Initialize hold timer with required hold duration."""
        self._seconds = max(0.0, seconds)
        self._start_time: float | None = None

    def start(self) -> None:
        """Start timing if not already running."""
        if self._start_time is None:
            self._start_time = time.perf_counter()

    def reset(self) -> None:
        """Stop and clear hold state."""
        self._start_time = None

    def held(self) -> bool:
        """Return True if hold duration has been reached."""
        if self._start_time is None:
            return False
        return (time.perf_counter() - self._start_time) >= self._seconds

    def progress(self) -> float:
        """Return normalized hold progress in [0, 1]."""
        if self._start_time is None or self._seconds == 0.0:
            return 0.0
        elapsed = time.perf_counter() - self._start_time
        return float(min(1.0, elapsed / self._seconds))


def make_history(window: int) -> MutableHistory:
    """Create a fixed-size coordinate history buffer for smoothing."""
    return deque(maxlen=max(1, window))
