"""Screen coordinate mapping with Windows DPI awareness and multi-monitor support.

Maps a normalized control box inside the mirrored camera frame to pixel
coordinates on the chosen monitor (primary, virtual desktop, or monitor index).
"""

from __future__ import annotations

import ctypes
import logging
import math
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScreenBounds:
    """Monitor rectangle in physical screen pixels."""

    left: int
    top: int
    width: int
    height: int

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height


@dataclass(frozen=True)
class ControlBox:
    """Normalized active region inside the camera frame [0, 1]."""

    x_min: float = 0.15
    x_max: float = 0.85
    y_min: float = 0.15
    y_max: float = 0.85

    def __post_init__(self) -> None:
        if not (0.0 <= self.x_min < self.x_max <= 1.0):
            raise ValueError(f"Invalid x bounds: ({self.x_min}, {self.x_max})")
        if not (0.0 <= self.y_min < self.y_max <= 1.0):
            raise ValueError(f"Invalid y bounds: ({self.y_min}, {self.y_max})")


def set_dpi_aware() -> None:
    """Enable per-monitor DPI awareness on Windows so pixel coordinates match reality."""
    if sys.platform != "win32":
        return

    try:
        # PROCESS_PER_MONITOR_DPI_AWARE = 2
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return
    except (AttributeError, OSError):
        pass

    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except (AttributeError, OSError):
        logger.warning("Failed to enable DPI awareness.")


def _enumerate_windows_monitors() -> list[ScreenBounds]:
    monitors: list[ScreenBounds] = []
    MONITORINFOF_PRIMARY = 0x00000001

    class MONITORINFO(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    MonitorEnumProc = ctypes.WINFUNCTYPE(
        wintypes.BOOL,
        wintypes.HMONITOR,
        wintypes.HDC,
        ctypes.POINTER(wintypes.RECT),
        wintypes.LPARAM,
    )

    primary: list[ScreenBounds] = []
    others: list[ScreenBounds] = []

    def _cb(hmon, hdc, lprect, lparam) -> bool:
        info = MONITORINFO()
        info.cbSize = ctypes.sizeof(MONITORINFO)
        if ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(info)):
            r = info.rcMonitor
            bounds = ScreenBounds(
                left=int(r.left),
                top=int(r.top),
                width=int(r.right - r.left),
                height=int(r.bottom - r.top),
            )
            if info.dwFlags & MONITORINFOF_PRIMARY:
                primary.append(bounds)
            else:
                others.append(bounds)
        return True

    user32 = ctypes.windll.user32
    user32.EnumDisplayMonitors(0, 0, MonitorEnumProc(_cb), 0)
    monitors.extend(primary)
    monitors.extend(others)
    return monitors


def get_screen_bounds(monitor: Union[str, int] = "primary") -> ScreenBounds:
    """Resolve monitor specification ('primary', 'virtual', or 0-based index)."""
    if sys.platform != "win32":
        return ScreenBounds(left=0, top=0, width=1920, height=1080)

    user32 = ctypes.windll.user32

    if isinstance(monitor, str) and monitor.lower() == "virtual":
        left = int(user32.GetSystemMetrics(76))    # SM_XVIRTUALSCREEN
        top = int(user32.GetSystemMetrics(77))     # SM_YVIRTUALSCREEN
        width = int(user32.GetSystemMetrics(78))   # SM_CXVIRTUALSCREEN
        height = int(user32.GetSystemMetrics(79))  # SM_CYVIRTUALSCREEN
        return ScreenBounds(left=left, top=top, width=width, height=height)

    monitors = _enumerate_windows_monitors()
    if not monitors:
        width = int(user32.GetSystemMetrics(0))
        height = int(user32.GetSystemMetrics(1))
        return ScreenBounds(left=0, top=0, width=width, height=height)

    if isinstance(monitor, str) and monitor.lower() == "primary":
        return monitors[0]

    try:
        idx = int(monitor)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid monitor spec {monitor!r}. Use 'primary', 'virtual', or an integer index."
        ) from exc

    if not (0 <= idx < len(monitors)):
        raise IndexError(f"Monitor index {idx} out of range (found {len(monitors)} monitors).")
    return monitors[idx]


def clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


# Weighted rigid palm landmarks (immune to finger pinching; averages out jitter)
PALM_ANCHOR_WEIGHTS: tuple[tuple[int, float], ...] = (
    (0, 0.15),   # Wrist
    (5, 0.30),   # Index MCP
    (9, 0.25),   # Middle MCP
    (13, 0.15),  # Ring MCP
    (17, 0.15),  # Pinky MCP
)


class ScreenMapper:
    """Maps normalized hand coordinates inside a control box to screen pixels."""

    def __init__(
        self,
        box: ControlBox | None = None,
        monitor: Union[str, int] = "primary",
        cursor_landmark: int = 5,
        anchor_mode: str = "palm_centroid",
        sensitivity: float = 1.0,
        accel_strength: float = 0.0,
        max_jump_norm: float = 0.22,
        dpi_aware: bool = True,
    ) -> None:
        if sensitivity <= 0:
            raise ValueError(f"sensitivity must be positive, got {sensitivity!r}.")
        if accel_strength < 0:
            raise ValueError(f"accel_strength must be non-negative, got {accel_strength!r}.")
        if anchor_mode not in ("palm_centroid", "landmark"):
            raise ValueError(f"Unknown anchor_mode {anchor_mode!r}. Use 'palm_centroid' or 'landmark'.")
        if dpi_aware:
            set_dpi_aware()
        self.box = box or ControlBox()
        self.monitor = monitor
        self.cursor_landmark = cursor_landmark
        self.anchor_mode = anchor_mode
        self.sensitivity = float(sensitivity)
        self.accel_strength = float(accel_strength)
        self.max_jump_norm = float(max_jump_norm)
        self._last_norm_anchor: Optional[tuple[float, float]] = None
        self._rejected_jumps: int = 0
        self.bounds = get_screen_bounds(monitor)
        logger.info(
            "ScreenMapper ready: monitor=%r bounds=%s box=(%.2f..%.2f, %.2f..%.2f) sens=%.2f accel=%.2f anchor=%s",
            monitor,
            self.bounds,
            self.box.x_min,
            self.box.x_max,
            self.box.y_min,
            self.box.y_max,
            self.sensitivity,
            self.accel_strength,
            self.anchor_mode,
        )

    def reset_anchor(self) -> None:
        self._last_norm_anchor = None
        self._rejected_jumps = 0

    def extract_anchor(self, landmarks: np.ndarray) -> tuple[float, float]:
        """Extract normalized (x, y) anchor point using rigid palm centroid or single landmark."""
        if self.anchor_mode == "palm_centroid":
            total_w = 0.0
            ax = 0.0
            ay = 0.0
            for idx, w in PALM_ANCHOR_WEIGHTS:
                ax += float(landmarks[idx][0]) * w
                ay += float(landmarks[idx][1]) * w
                total_w += w
            raw = (ax / total_w, ay / total_w)
        else:
            pt = landmarks[self.cursor_landmark]
            raw = (float(pt[0]), float(pt[1]))

        # Single-frame outlier gate: ignore impossible teleport spikes from blur glitches.
        if self._last_norm_anchor is not None and self.max_jump_norm > 0:
            dist = math.hypot(raw[0] - self._last_norm_anchor[0], raw[1] - self._last_norm_anchor[1])
            if dist > self.max_jump_norm and self._rejected_jumps < 2:
                self._rejected_jumps += 1
                return self._last_norm_anchor

        self._rejected_jumps = 0
        self._last_norm_anchor = raw
        return raw

    def refresh_bounds(self) -> ScreenBounds:
        self.bounds = get_screen_bounds(self.monitor)
        return self.bounds

    def effective_box_tuple(self) -> tuple[float, float, float, float]:
        """Return (x_min, x_max, y_min, y_max) scaled around center by sensitivity."""
        cx = (self.box.x_min + self.box.x_max) * 0.5
        cy = (self.box.y_min + self.box.y_max) * 0.5
        half_w = (self.box.x_max - self.box.x_min) * 0.5 / self.sensitivity
        half_h = (self.box.y_max - self.box.y_min) * 0.5 / self.sensitivity
        return (cx - half_w, cx + half_w, cy - half_h, cy + half_h)

    def _apply_accel_curve(self, offset_from_center: float) -> float:
        """Apply a symmetric power curve in [-1, 1] for fine center precision & easy corner reach."""
        d = clamp(offset_from_center, -1.0, 1.0)
        if self.accel_strength <= 0.0:
            return d
        exponent = 1.0 + self.accel_strength
        return math.copysign(abs(d) ** exponent, d)

    def map_point(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Map a normalized camera point [0..1] to screen pixel floats."""
        cx = (self.box.x_min + self.box.x_max) * 0.5
        cy = (self.box.y_min + self.box.y_max) * 0.5
        half_x = (self.box.x_max - self.box.x_min) * 0.5
        half_y = (self.box.y_max - self.box.y_min) * 0.5
        dx = self._apply_accel_curve((x_norm - cx) / half_x * self.sensitivity)
        dy = self._apply_accel_curve((y_norm - cy) / half_y * self.sensitivity)
        u = 0.5 + 0.5 * dx
        v = 0.5 + 0.5 * dy
        screen_x = self.bounds.left + u * (self.bounds.width - 1)
        screen_y = self.bounds.top + v * (self.bounds.height - 1)
        return (screen_x, screen_y)

    def map_landmarks(self, landmarks: np.ndarray) -> tuple[float, float]:
        """Map the stabilized anchor point (rigid palm centroid by default)."""
        ax, ay = self.extract_anchor(landmarks)
        return self.map_point(ax, ay)

    def draw_control_box(self, frame: np.ndarray) -> np.ndarray:
        """Draw the effective (sensitivity-adjusted) control box onto a debug frame."""
        h, w = frame.shape[:2]
        ex_min, ex_max, ey_min, ey_max = self.effective_box_tuple()
        x1 = int(round(clamp(ex_min, 0.0, 1.0) * w))
        y1 = int(round(clamp(ey_min, 0.0, 1.0) * h))
        x2 = int(round(clamp(ex_max, 0.0, 1.0) * w))
        y2 = int(round(clamp(ey_max, 0.0, 1.0) * h))
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        return frame
