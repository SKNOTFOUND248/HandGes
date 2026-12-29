"""Asynchronous Windows UI Automation magnetic target snapping.

Probes the UI element under/near the cursor on a low-frequency background
thread so the 90 Hz cursor loop is never blocked by COM calls. Gently pulls
the cursor toward the center of small interactive targets (buttons, tabs,
links, checkboxes, list/menu items) when moving slowly or pre-pinching.

Falls back cleanly to a no-op if unavailable (non-Windows or comtypes missing).
"""

from __future__ import annotations

import logging
import math
import sys
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)

# Windows UI Automation ControlType IDs for clickable/interactive controls
INTERACTIVE_CONTROL_TYPES: frozenset[int] = frozenset({
    50000,  # Button
    50002,  # CheckBox
    50003,  # ComboBox
    50005,  # Hyperlink
    50007,  # ListItem
    50011,  # MenuItem
    50013,  # RadioButton
    50018,  # TabItem
    50024,  # TreeItem
    50031,  # SplitButton
})

_UIA_CLSID = "{ff48dba4-60ef-4201-aa87-54103eef594e}"


@dataclass(frozen=True)
class MagnetConfig:
    enabled: bool = True
    strength: float = 0.42         # 0..1 gentle pull toward control center
    radius_px: float = 34.0        # Only snap if cursor is within this distance
    max_target_w: int = 240        # Ignore giant panes/webpages
    max_target_h: int = 90
    min_target_size: int = 12
    poll_hz: float = 12.0


def apply_magnet_pull(
    pos: tuple[float, float],
    target_center: Optional[tuple[float, float]],
    strength: float,
    radius_px: float,
) -> tuple[tuple[float, float], bool]:
    """Pure math helper: pull ``pos`` softly toward ``target_center`` if close enough."""
    if target_center is None or strength <= 0.0 or radius_px <= 0.0:
        return (pos, False)

    dx = target_center[0] - pos[0]
    dy = target_center[1] - pos[1]
    dist = math.hypot(dx, dy)
    if dist >= radius_px or dist < 1e-3:
        return (pos, dist < radius_px)

    # Stronger pull closer to center, smoothly fading to 0 at radius boundary.
    falloff = 1.0 - (dist / radius_px)
    pull = min(1.0, strength * (0.45 + 0.55 * falloff))
    return ((pos[0] + dx * pull, pos[1] + dy * pull), True)


class MagneticTargetSnapper:
    """Background UI Automation target finder with lock-free read snapshots."""

    def __init__(self, config: MagnetConfig | None = None) -> None:
        self.config = config or MagnetConfig()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._query_pos: Optional[tuple[int, int]] = None
        self._target_center: Optional[tuple[float, float]] = None
        self._available: bool = False

    @property
    def is_available(self) -> bool:
        return self._available

    def start(self) -> "MagneticTargetSnapper":
        if not self.config.enabled or sys.platform != "win32":
            return self
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._probe_loop,
            name="handges-magnet",
            daemon=True,
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        with self._lock:
            self._target_center = None
            self._query_pos = None

    def set_query_pos(self, pos: Optional[tuple[float, float]]) -> None:
        with self._lock:
            if pos is None:
                self._query_pos = None
                self._target_center = None
            else:
                self._query_pos = (int(round(pos[0])), int(round(pos[1])))

    def snap(
        self,
        pos: tuple[float, float],
        strength_boost: float = 1.0,
    ) -> tuple[tuple[float, float], bool]:
        """Return (possibly magnetized pos, is_snapped)."""
        if not self.config.enabled:
            return (pos, False)
        with self._lock:
            center = self._target_center
        eff_strength = min(0.85, self.config.strength * strength_boost)
        return apply_magnet_pull(pos, center, eff_strength, self.config.radius_px)

    def _probe_loop(self) -> None:
        try:
            import comtypes
            import comtypes.client

            comtypes.CoInitialize()
        except Exception as exc:
            logger.info("Magnetic UI snapping disabled (comtypes unavailable): %s", exc)
            return

        auto = None
        try:
            mod = comtypes.client.GetModule("UIAutomationCore.dll")
            clsid = comtypes.GUID(_UIA_CLSID)
            auto = comtypes.client.CreateObject(clsid, interface=mod.IUIAutomation)
            self._available = True
            logger.info("Magnetic UI target snapping active (poll=%.0f Hz)", self.config.poll_hz)

            interval = 1.0 / max(1.0, self.config.poll_hz)
            last_q: Optional[tuple[int, int]] = None

            while not self._stop_event.is_set():
                t0 = time.monotonic()
                with self._lock:
                    q = self._query_pos

                if q is None:
                    with self._lock:
                        self._target_center = None
                    last_q = None
                elif last_q is None or abs(q[0] - last_q[0]) >= 3 or abs(q[1] - last_q[1]) >= 3:
                    last_q = q
                    found: Optional[tuple[float, float]] = None
                    try:
                        el = auto.ElementFromPoint(wintypes.POINT(q[0], q[1]))
                        if el is not None:
                            ctype = int(el.CurrentControlType)
                            if ctype in INTERACTIVE_CONTROL_TYPES:
                                r = el.CurrentBoundingRectangle
                                w = int(r.right - r.left)
                                h = int(r.bottom - r.top)
                                if (
                                    self.config.min_target_size <= w <= self.config.max_target_w
                                    and self.config.min_target_size <= h <= self.config.max_target_h
                                ):
                                    found = (r.left + w * 0.5, r.top + h * 0.5)
                    except Exception:
                        found = None
                    with self._lock:
                        self._target_center = found

                wait_s = interval - (time.monotonic() - t0)
                if wait_s > 0:
                    self._stop_event.wait(timeout=wait_s)
        except Exception as exc:
            logger.info("Magnetic UI snapping stopped: %s", exc)
        finally:
            self._available = False
            auto = None
            try:
                comtypes.CoUninitialize()
            except Exception:
                pass
