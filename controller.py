"""Mouse action state machine driven by debounced hand gestures.

Always releases held mouse buttons on hand loss, pause, or shutdown.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from pynput.mouse import Button, Controller as MouseController

from gestures import Gesture, GestureReading

logger = logging.getLogger(__name__)


class ControllerState(str, Enum):
    IDLE = "IDLE"
    PINCHED = "PINCHED"
    DRAG = "DRAG"
    SCROLL = "SCROLL"


@dataclass(frozen=True)
class ControllerConfig:
    drag_hold_s: float = 0.35
    drag_move_px: float = 12.0
    double_click_s: float = 0.40
    scroll_gain: float = 0.08
    scroll_deadzone_px: float = 2.0
    pause_hold_s: float = 1.0


class HandMouseController:
    """Translates filtered cursor positions and gestures into mouse events."""

    def __init__(
        self,
        config: ControllerConfig | None = None,
        screen_height: int = 1080,
        mouse: Optional[MouseController] = None,
    ) -> None:
        self.config = config or ControllerConfig()
        self.screen_height = max(1, int(screen_height))
        self.mouse = mouse if mouse is not None else MouseController()

        self.state: ControllerState = ControllerState.IDLE
        self.paused: bool = False

        self._left_button_down: bool = False
        self._pinch_start_time: float = 0.0
        self._pinch_start_pos: tuple[float, float] = (0.0, 0.0)
        self._last_click_time: float = 0.0

        self._right_click_latched: bool = False

        self._last_scroll_y: Optional[float] = None
        self._scroll_accum: float = 0.0

        self._palm_hold_start: Optional[float] = None
        self._palm_toggle_latched: bool = False

    def _move_cursor(self, x: float, y: float) -> None:
        self.mouse.position = (int(round(x)), int(round(y)))

    def _press_left(self) -> None:
        if not self._left_button_down:
            self.mouse.press(Button.left)
            self._left_button_down = True

    def _release_left(self) -> None:
        if self._left_button_down:
            try:
                self.mouse.release(Button.left)
            finally:
                self._left_button_down = False

    def release_all(self) -> None:
        """Immediately release any held mouse buttons and return to IDLE."""
        self._release_left()
        self.state = ControllerState.IDLE
        self._right_click_latched = False
        self._last_scroll_y = None
        self._scroll_accum = 0.0

    def on_hand_lost(self) -> None:
        """Called when no hand is detected; releases buttons and resets holds."""
        self.release_all()
        self._palm_hold_start = None
        self._palm_toggle_latched = False

    def set_paused(self, paused: bool) -> None:
        if paused != self.paused:
            self.paused = paused
            self.release_all()
            logger.info("Controller %s", "PAUSED" if paused else "RESUMED")

    def toggle_pause(self) -> bool:
        self.set_paused(not self.paused)
        return self.paused

    def _check_palm_pause_toggle(self, gesture: Gesture, now: float) -> bool:
        """Return True if open palm has been held long enough to toggle pause."""
        if gesture != Gesture.OPEN_PALM:
            self._palm_hold_start = None
            self._palm_toggle_latched = False
            return False

        if self._palm_toggle_latched:
            return False

        if self._palm_hold_start is None:
            self._palm_hold_start = now
            return False

        if (now - self._palm_hold_start) >= self.config.pause_hold_s:
            self._palm_toggle_latched = True
            self.toggle_pause()
            return True

        return False

    def update(
        self,
        pos: tuple[float, float],
        reading: GestureReading,
        now: float,
    ) -> ControllerState:
        """Advance the state machine by one frame."""
        gesture = reading.gesture

        # Open palm held 1 s toggles pause/resume in either state.
        if self._check_palm_pause_toggle(gesture, now):
            return self.state

        if self.paused:
            self.release_all()
            return self.state

        # Reset right-click latch when gesture leaves MIDDLE_PINCH.
        if gesture != Gesture.MIDDLE_PINCH:
            self._right_click_latched = False

        if self.state == ControllerState.IDLE:
            self._move_cursor(pos[0], pos[1])

            if gesture == Gesture.INDEX_PINCH:
                self.state = ControllerState.PINCHED
                self._pinch_start_time = now
                self._pinch_start_pos = pos
            elif gesture == Gesture.MIDDLE_PINCH and not self._right_click_latched:
                self.mouse.click(Button.right, 1)
                self._right_click_latched = True
                logger.debug("Right click at (%.0f, %.0f)", pos[0], pos[1])
            elif gesture == Gesture.SCROLL:
                self.state = ControllerState.SCROLL
                self._last_scroll_y = reading.scroll_y
                self._scroll_accum = 0.0

        elif self.state == ControllerState.PINCHED:
            # Cursor stays frozen during initial pinch so clicks don't drift.
            if gesture != Gesture.INDEX_PINCH:
                # Quick release -> left click (Windows handles double-click timing).
                self.mouse.click(Button.left, 1)
                is_double = (now - self._last_click_time) <= self.config.double_click_s
                self._last_click_time = now
                logger.debug(
                    "%s click at (%.0f, %.0f)",
                    "Double" if is_double else "Left",
                    self._pinch_start_pos[0],
                    self._pinch_start_pos[1],
                )
                self.state = ControllerState.IDLE
            else:
                held = now - self._pinch_start_time
                moved = math.hypot(
                    pos[0] - self._pinch_start_pos[0],
                    pos[1] - self._pinch_start_pos[1],
                )
                if held >= self.config.drag_hold_s or moved >= self.config.drag_move_px:
                    self._press_left()
                    self._move_cursor(pos[0], pos[1])
                    self.state = ControllerState.DRAG
                    logger.debug("Drag start (held=%.2fs, moved=%.1fpx)", held, moved)

        elif self.state == ControllerState.DRAG:
            self._move_cursor(pos[0], pos[1])
            if gesture != Gesture.INDEX_PINCH:
                self._release_left()
                self.state = ControllerState.IDLE
                logger.debug("Drag end at (%.0f, %.0f)", pos[0], pos[1])

        elif self.state == ControllerState.SCROLL:
            if gesture != Gesture.SCROLL:
                self._last_scroll_y = None
                self._scroll_accum = 0.0
                self.state = ControllerState.IDLE
            else:
                if self._last_scroll_y is not None:
                    dy_px = (self._last_scroll_y - reading.scroll_y) * self.screen_height
                    if abs(dy_px) >= self.config.scroll_deadzone_px:
                        self._scroll_accum += dy_px * self.config.scroll_gain
                        ticks = int(self._scroll_accum)
                        if ticks != 0:
                            self.mouse.scroll(0, ticks)
                            self._scroll_accum -= ticks
                self._last_scroll_y = reading.scroll_y

        return self.state
