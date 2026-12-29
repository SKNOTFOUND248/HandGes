"""Screen coordinate mapping with Windows DPI awareness and multi-monitor support.

Maps a normalized control box inside the mirrored camera frame to pixel
coordinates on the chosen monitor (primary, virtual desktop, or monitor index).
"""

from __future__ import annotations

import ctypes
import logging
import sys
from ctypes import wintypes
from dataclasses import dataclass
from typing import Union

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


class ScreenMapper:
    """Maps normalized hand coordinates inside a control box to screen pixels."""

    def __init__(
        self,
        box: ControlBox | None = None,
        monitor: Union[str, int] = "primary",
        cursor_landmark: int = 5,
        sensitivity: float = 1.0,
        dpi_aware: bool = True,
    ) -> None:
        if sensitivity <= 0:
            raise ValueError(f"sensitivity must be positive, got {sensitivity!r}.")
        if dpi_aware:
            set_dpi_aware()
        self.box = box or ControlBox()
        self.monitor = monitor
        self.cursor_landmark = cursor_landmark
        self.sensitivity = float(sensitivity)
        self.bounds = get_screen_bounds(monitor)
        logger.info(
            "ScreenMapper ready: monitor=%r bounds=%s box=(%.2f..%.2f, %.2f..%.2f) sens=%.2f lm=%d",
            monitor,
            self.bounds,
            self.box.x_min,
            self.box.x_max,
            self.box.y_min,
            self.box.y_max,
            self.sensitivity,
            self.cursor_landmark,
        )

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

    def map_point(self, x_norm: float, y_norm: float) -> tuple[float, float]:
        """Map a normalized camera point [0..1] to screen pixel floats."""
        cx = (self.box.x_min + self.box.x_max) * 0.5
        cy = (self.box.y_min + self.box.y_max) * 0.5
        span_x = self.box.x_max - self.box.x_min
        span_y = self.box.y_max - self.box.y_min
        u = clamp(0.5 + (x_norm - cx) / span_x * self.sensitivity, 0.0, 1.0)
        v = clamp(0.5 + (y_norm - cy) / span_y * self.sensitivity, 0.0, 1.0)
        screen_x = self.bounds.left + u * (self.bounds.width - 1)
        screen_y = self.bounds.top + v * (self.bounds.height - 1)
        return (screen_x, screen_y)

    def map_landmarks(self, landmarks: np.ndarray) -> tuple[float, float]:
        """Map the configured anchor landmark (default: index MCP, index 5)."""
        pt = landmarks[self.cursor_landmark]
        return self.map_point(float(pt[0]), float(pt[1]))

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
