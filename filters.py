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
    """Two-dimensional One Euro filter for (x, y) screen coordinates."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._fy = OneEuroFilter(min_cutoff=min_cutoff, beta=beta, d_cutoff=d_cutoff)
        self._last_time: Optional[float] = None

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
        self._last_time = None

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

        return (self._fx.filter(x, dt), self._fy.filter(y, dt))
