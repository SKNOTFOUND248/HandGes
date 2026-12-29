"""One Euro low-pass filter for jitter-free, low-latency cursor smoothing.

Reference: Casiez, Roussel, Vogel (CHI 2012)
    dx_hat = lowpass((x - x_prev) / dt, d_cutoff)
    cutoff = min_cutoff + beta * |dx_hat|
    alpha  = 1 / (1 + 1 / (2 * pi * cutoff * dt))
    x_hat  = alpha * x + (1 - alpha) * x_hat_prev
"""

from __future__ import annotations

import math
from typing import Optional


def _smoothing_factor(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * cutoff)
    return 1.0 / (1.0 + tau / dt)


def _exponential_smoothing(alpha: float, value: float, prev: float) -> float:
    return alpha * value + (1.0 - alpha) * prev


class OneEuroFilter:
    """Scalar One Euro filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        if min_cutoff <= 0 or d_cutoff <= 0:
            raise ValueError("min_cutoff and d_cutoff must be positive.")
        if beta < 0:
            raise ValueError("beta must be non-negative.")

        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self._x_prev: Optional[float] = None
        self._dx_hat: float = 0.0
        self._x_hat: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_hat = 0.0
        self._x_hat = None

    @property
    def initialized(self) -> bool:
        return self._x_hat is not None

    def filter(self, value: float, dt: float) -> float:
        x = float(value)
        if self._x_hat is None or self._x_prev is None:
            self._x_prev = x
            self._x_hat = x
            self._dx_hat = 0.0
            return x

        if dt <= 0.0:
            return self._x_hat

        dx = (x - self._x_prev) / dt
        a_d = _smoothing_factor(dt, self.d_cutoff)
        self._dx_hat = _exponential_smoothing(a_d, dx, self._dx_hat)

        cutoff = self.min_cutoff + self.beta * abs(self._dx_hat)
        a = _smoothing_factor(dt, cutoff)
        self._x_hat = _exponential_smoothing(a, x, self._x_hat)
        self._x_prev = x
        return self._x_hat


class OneEuroFilter2D:
    """Two-dimensional One Euro filter with optional micro-jitter deadzone."""

    def __init__(
        self,
        min_cutoff: float = 0.4,
        beta: float = 0.015,
        d_cutoff: float = 1.0,
        deadzone_px: float = 0.0,
    ) -> None:
        if deadzone_px < 0:
            raise ValueError("deadzone_px must be non-negative.")
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self.deadzone_px = float(deadzone_px)
        self._last_time: Optional[float] = None
        self._last_out: Optional[tuple[float, float]] = None

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_time = None
        self._last_out = None

    def filter(
        self,
        x: float,
        y: float,
        dt: Optional[float] = None,
        timestamp: Optional[float] = None,
    ) -> tuple[float, float]:
        if dt is None:
            if timestamp is None:
                raise ValueError("Provide either dt or timestamp.")
            if self._last_time is None:
                dt = 0.0
            else:
                dt = timestamp - self._last_time
            self._last_time = timestamp
        elif timestamp is not None:
            self._last_time = timestamp

        out = (self._fx.filter(x, dt), self._fy.filter(y, dt))

        # Soft deadzone suppresses tiny stationary jitter without snapping harshly.
        if self.deadzone_px > 0 and self._last_out is not None:
            dx = out[0] - self._last_out[0]
            dy = out[1] - self._last_out[1]
            dist = math.hypot(dx, dy)
            if dist < self.deadzone_px:
                return self._last_out
            # Ramp smoothly beyond deadzone so crossing the edge never jumps.
            scale = (dist - self.deadzone_px) / dist
            # Keep filter output moving continuously while blending anchor gently.
            out = (
                self._last_out[0] + dx * max(0.35, scale),
                self._last_out[1] + dy * max(0.35, scale),
            )

        self._last_out = out
        return out


class CursorInterpolator:
    """Critically-damped exponential smoother for high-FPS cursor rendering (60-120 Hz)."""

    def __init__(self, response_hz: float = 28.0) -> None:
        if response_hz <= 0:
            raise ValueError("response_hz must be positive.")
        self.response_hz = float(response_hz)
        self._current: Optional[tuple[float, float]] = None

    def reset(self, pos: Optional[tuple[float, float]] = None) -> None:
        self._current = pos

    def step(
        self,
        target: tuple[float, float],
        dt: float,
        damping_scale: float = 1.0,
    ) -> tuple[float, float]:
        if self._current is None or dt <= 0.0:
            self._current = target
            return target
        # Frame-rate independent exponential smoothing toward target.
        rate = max(0.0, self.response_hz * damping_scale)
        alpha = 1.0 - math.exp(-rate * dt)
        cx = self._current[0] + (target[0] - self._current[0]) * alpha
        cy = self._current[1] + (target[1] - self._current[1]) * alpha
        self._current = (cx, cy)
        return self._current
