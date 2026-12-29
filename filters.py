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
    """Critically-damped smoother with clamped velocity lead for 60-120 Hz cursor rendering."""

    def __init__(
        self,
        response_hz: float = 28.0,
        prediction_s: float = 0.0,
        max_lead_px: float = 18.0,
    ) -> None:
        if response_hz <= 0:
            raise ValueError("response_hz must be positive.")
        if prediction_s < 0:
            raise ValueError("prediction_s must be non-negative.")
        if max_lead_px < 0:
            raise ValueError("max_lead_px must be non-negative.")
        self.response_hz = float(response_hz)
        self.prediction_s = float(prediction_s)
        self.max_lead_px = float(max_lead_px)
        self._current: Optional[tuple[float, float]] = None
        self._last_target: Optional[tuple[float, float]] = None
        self._vel: tuple[float, float] = (0.0, 0.0)

    def reset(self, pos: Optional[tuple[float, float]] = None) -> None:
        self._current = pos
        self._last_target = pos
        self._vel = (0.0, 0.0)

    def _update_velocity(self, target: tuple[float, float], dt: float) -> None:
        if self._last_target is None or dt <= 0.0:
            self._last_target = target
            self._vel = (0.0, 0.0)
            return
        dx = target[0] - self._last_target[0]
        dy = target[1] - self._last_target[1]
        if dx == 0.0 and dy == 0.0:
            # Decay velocity smoothly between camera frames.
            decay = math.exp(-12.0 * dt)
            self._vel = (self._vel[0] * decay, self._vel[1] * decay)
            return
        # Zero lead immediately on direction reversal to prevent overshoot.
        dot = dx * self._vel[0] + dy * self._vel[1]
        inst_vx = dx / dt
        inst_vy = dy / dt
        if dot < 0.0:
            self._vel = (inst_vx * 0.25, inst_vy * 0.25)
        else:
            blend = 0.45
            self._vel = (
                self._vel[0] + (inst_vx - self._vel[0]) * blend,
                self._vel[1] + (inst_vy - self._vel[1]) * blend,
            )
        self._last_target = target

    def step(
        self,
        target: tuple[float, float],
        dt: float,
        damping_scale: float = 1.0,
    ) -> tuple[float, float]:
        if self._current is None or dt <= 0.0:
            self.reset(target)
            return target

        self._update_velocity(target, dt)

        aim_x, aim_y = target
        if self.prediction_s > 0.0 and self.max_lead_px > 0.0 and damping_scale >= 0.8:
            lead_x = self._vel[0] * self.prediction_s
            lead_y = self._vel[1] * self.prediction_s
            lead_mag = math.hypot(lead_x, lead_y)
            if lead_mag > self.max_lead_px:
                scale = self.max_lead_px / lead_mag
                lead_x *= scale
                lead_y *= scale
            aim_x += lead_x
            aim_y += lead_y

        # Frame-rate independent exponential smoothing toward (predicted) target.
        rate = max(0.0, self.response_hz * damping_scale)
        alpha = 1.0 - math.exp(-rate * dt)
        cx = self._current[0] + (aim_x - self._current[0]) * alpha
        cy = self._current[1] + (aim_y - self._current[1]) * alpha
        self._current = (cx, cy)
        return self._current
