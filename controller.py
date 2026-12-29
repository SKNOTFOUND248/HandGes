"""Mouse action state machine driven by debounced hand gestures.

Always releases held mouse buttons on hand loss, pause, or shutdown.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Optional

from pynput.keyboard import Controller as KeyboardController, Key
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
    drag_hold_s: float = 0.55
    drag_min_move_px: float = 15.0    # Held pinch only drags if cursor actually moves
    drag_move_px: float = 45.0        # Fast-drag distance threshold
    click_settle_s: float = 0.015     # Hover settle before DOWN (helps Win11 taskbar)
    click_hold_s: float = 0.030       # Real-mouse DOWN->UP duration
    double_click_s: float = 0.40
    scroll_gain: float = 0.08
    scroll_deadzone_px: float = 2.0
    scroll_exit_cooldown_s: float = 0.45
    pause_hold_s: float = 1.5
    enable_palm_pause: bool = True
    enable_fist_recenter: bool = True
    enable_swipe: bool = True
    swipe_mode: str = "scroll"        # "scroll" (+1/-1 wheel) | "arrow" (Up/Down keys)
    swipe_scroll_ticks: int = 1       # Wheel ticks per swipe (+1 up, -1 down)
    swipe_min_distance: float = 0.13  # Normalized camera height fraction
    swipe_min_speed: float = 0.65     # Frame heights per second
    swipe_window_s: float = 0.28      # Max lookback window for a flick
    swipe_cooldown_s: float = 0.65    # Ignores return stroke after firing
    pre_pinch_ratio: float = 0.42
    pre_pinch_damping: float = 0.25


class HandMouseController:
    """Translates filtered cursor positions and gestures into mouse events."""

    def __init__(
        self,
        config: ControllerConfig | None = None,
        screen_height: int = 1080,
        screen_center: Optional[tuple[float, float]] = None,
        mouse: Optional[MouseController] = None,
        keyboard: Optional[KeyboardController] = None,
        direct_move: bool = True,
        on_click: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.config = config or ControllerConfig()
        self.screen_height = max(1, int(screen_height))
        self.screen_center: tuple[float, float] = (
            screen_center if screen_center is not None else (960.0, self.screen_height * 0.5)
        )
        self.mouse = mouse if mouse is not None else MouseController()
        self._keyboard = keyboard
        self.direct_move = direct_move
        self._on_click = on_click

        self.state: ControllerState = ControllerState.IDLE
        self.paused: bool = False
        self._fist_centered: bool = False
        self._swipe_samples: deque[tuple[float, float]] = deque()
        self._swipe_cooldown_until: float = 0.0

        self._lock = threading.Lock()
        self._target_pos: Optional[tuple[float, float]] = None
        self._target_damping: float = 1.0

        self._left_button_down: bool = False
        self._pinch_start_time: float = 0.0
        self._pinch_start_pos: tuple[float, float] = (0.0, 0.0)
        self._last_click_time: float = 0.0

        self._right_click_latched: bool = False

        self._last_scroll_y: Optional[float] = None
        self._scroll_accum: float = 0.0
        self._scroll_cooldown_until: float = 0.0
        self._last_scroll_tick_time: float = -10.0

        self._palm_hold_start: Optional[float] = None
        self._palm_toggle_latched: bool = False

    def get_cursor_target(self) -> tuple[Optional[tuple[float, float]], float]:
        """Thread-safe snapshot of (target_pos, damping_scale) for the cursor ticker."""
        with self._lock:
            return (self._target_pos, self._target_damping)

    def _set_cursor_target(
        self,
        pos: Optional[tuple[float, float]],
        damping: float = 1.0,
    ) -> None:
        with self._lock:
            self._target_pos = pos
            self._target_damping = damping

    def _move_cursor(self, x: float, y: float, damping: float = 1.0) -> None:
        if self.direct_move:
            self.mouse.position = (int(round(x)), int(round(y)))
        self._set_cursor_target((x, y), damping=damping)

    def apply_interpolated_cursor(self, x: float, y: float) -> None:
        """Called by the high-FPS cursor ticker thread."""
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
        self._set_cursor_target(None, damping=1.0)
        self._right_click_latched = False
        self._last_scroll_y = None
        self._scroll_accum = 0.0
        self._scroll_cooldown_until = 0.0
        self._last_scroll_tick_time = -10.0
        self._fist_centered = False
        self._swipe_samples.clear()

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

    def _fire_swipe(self, direction: int) -> None:
        """Execute a discrete +1 (up) or -1 (down) swipe action."""
        label = "UP" if direction > 0 else "DOWN"
        if self.config.swipe_mode.lower() == "arrow":
            if self._keyboard is None:
                self._keyboard = KeyboardController()
            key = Key.up if direction > 0 else Key.down
            self._keyboard.tap(key)
            logger.info("Swipe %s (arrow key)", label)
        else:
            ticks = max(1, int(self.config.swipe_scroll_ticks)) * direction
            self.mouse.scroll(0, ticks)
            logger.info("Swipe %s (scroll %+d)", label, ticks)

    def _check_swipe(self, gesture: Gesture, palm_y: float, now: float) -> bool:
        """Detect a quick vertical OPEN_PALM flick (up -> +1, down -> -1)."""
        if not self.config.enable_swipe or gesture != Gesture.OPEN_PALM:
            self._swipe_samples.clear()
            return False

        if now < self._swipe_cooldown_until:
            self._swipe_samples.clear()
            return False

        self._swipe_samples.append((now, palm_y))
        cutoff = now - self.config.swipe_window_s
        while self._swipe_samples and self._swipe_samples[0][0] < cutoff:
            self._swipe_samples.popleft()

        if len(self._swipe_samples) < 2:
            return False

        t0, y0 = self._swipe_samples[0]
        dt = now - t0
        if dt < 0.05:
            return False

        dy = palm_y - y0
        speed = abs(dy) / dt
        if abs(dy) >= self.config.swipe_min_distance and speed >= self.config.swipe_min_speed:
            direction = 1 if dy < 0 else -1
            self._fire_swipe(direction)
            self._swipe_samples.clear()
            self._swipe_cooldown_until = now + self.config.swipe_cooldown_s
            # A flick resets the hold-to-pause timer so swiping never pauses by mistake.
            self._palm_hold_start = now
            return True

        return False

    def _check_palm_pause_toggle(self, gesture: Gesture, now: float) -> bool:
        """Return True if open palm has been held long enough to toggle pause."""
        if not self.config.enable_palm_pause or gesture != Gesture.OPEN_PALM:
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

        # Open-palm quick vertical flick -> discrete +1 / -1 swipe (great for Reels/Shorts).
        if self._check_swipe(gesture, reading.scroll_y, now):
            return self.state

        # Closed fist / Rock pose: stop tracking, release buttons, and smoothly
        # park the cursor at the center of the active screen until hand opens.
        if self.config.enable_fist_recenter and gesture == Gesture.FIST:
            if not self._fist_centered:
                self._release_left()
                self.state = ControllerState.IDLE
                self._last_scroll_y = None
                self._scroll_accum = 0.0
                self._move_cursor(self.screen_center[0], self.screen_center[1], damping=0.8)
                self._fist_centered = True
                logger.info(
                    "Fist (rock) — cursor paused & centered at (%.0f, %.0f)",
                    self.screen_center[0],
                    self.screen_center[1],
                )
            else:
                self._set_cursor_target(self.screen_center, damping=0.8)
            return self.state
        self._fist_centered = False

        # Reset right-click latch when gesture leaves MIDDLE_PINCH.
        if gesture != Gesture.MIDDLE_PINCH:
            self._right_click_latched = False

        if self.state == ControllerState.IDLE:
            # Pre-pinch damping: gently steady cursor as thumb nears index tip.
            in_scroll_cooldown = now < self._scroll_cooldown_until
            damping = 1.0
            if (
                not in_scroll_cooldown
                and self.config.pre_pinch_ratio > 0
                and reading.index_pinch_ratio < self.config.pre_pinch_ratio
                and gesture == Gesture.MOVE
            ):
                damping = self.config.pre_pinch_damping
            self._move_cursor(pos[0], pos[1], damping=damping)

            if gesture == Gesture.INDEX_PINCH and not in_scroll_cooldown:
                self.state = ControllerState.PINCHED
                self._pinch_start_time = now
                self._pinch_start_pos = pos
                self._set_cursor_target(pos, damping=0.0)
            elif gesture == Gesture.MIDDLE_PINCH and not self._right_click_latched and not in_scroll_cooldown:
                self.mouse.click(Button.right, 1)
                self._right_click_latched = True
                if self._on_click is not None:
                    self._on_click("right")
                logger.info("Right click at (%.0f, %.0f)", pos[0], pos[1])
            elif gesture == Gesture.SCROLL:
                self.state = ControllerState.SCROLL
                self._set_cursor_target(None, damping=1.0)
                self._last_scroll_y = reading.scroll_y
                self._scroll_accum = 0.0

        elif self.state == ControllerState.PINCHED:
            # Cursor stays frozen during initial pinch so clicks don't drift.
            self._set_cursor_target(self._pinch_start_pos, damping=0.0)
            if gesture != Gesture.INDEX_PINCH:
                # Explicitly snap cursor right before clicking so the 90 Hz ticker
                # can never race a click onto a stale position. Use a real-mouse
                # DOWN -> hold -> UP sequence so Windows 11 taskbar/UI reliably fires.
                cx, cy = self._pinch_start_pos
                self.mouse.position = (int(round(cx)), int(round(cy)))
                if self.config.click_hold_s > 0.0:
                    if self.config.click_settle_s > 0.0:
                        time.sleep(self.config.click_settle_s)
                    self.mouse.press(Button.left)
                    time.sleep(self.config.click_hold_s)
                    self.mouse.release(Button.left)
                else:
                    self.mouse.click(Button.left, 1)
                if self._on_click is not None:
                    self._on_click("left")
                is_double = (now - self._last_click_time) <= self.config.double_click_s
                self._last_click_time = now
                logger.info(
                    "%s click at (%.0f, %.0f) (held=%.2fs)",
                    "Double" if is_double else "Left",
                    cx,
                    cy,
                    now - self._pinch_start_time,
                )
                self.state = ControllerState.IDLE
            else:
                held = now - self._pinch_start_time
                moved = math.hypot(
                    pos[0] - self._pinch_start_pos[0],
                    pos[1] - self._pinch_start_pos[1],
                )
                # Never turn a steady, stationary pinch into a drag just because
                # the user held carefully for ~0.5 s — require real movement too.
                should_drag = (
                    (held >= self.config.drag_hold_s and moved >= self.config.drag_min_move_px)
                    or moved >= self.config.drag_move_px
                )
                if should_drag:
                    self._press_left()
                    self._move_cursor(pos[0], pos[1], damping=1.0)
                    self.state = ControllerState.DRAG
                    logger.info("Drag start (held=%.2fs, moved=%.1fpx)", held, moved)

        elif self.state == ControllerState.DRAG:
            self._move_cursor(pos[0], pos[1], damping=1.0)
            if gesture != Gesture.INDEX_PINCH:
                self._release_left()
                self.state = ControllerState.IDLE
                logger.info("Drag end at (%.0f, %.0f)", pos[0], pos[1])

        elif self.state == ControllerState.SCROLL:
            if gesture != Gesture.SCROLL:
                self._last_scroll_y = None
                self._scroll_accum = 0.0
                # Only block clicks right after *actual* vertical scrolling occurred,
                # so a stationary V-sign can still transition naturally into a right-click.
                if (now - self._last_scroll_tick_time) < 0.6:
                    self._scroll_cooldown_until = now + self.config.scroll_exit_cooldown_s
                    self._right_click_latched = (gesture == Gesture.MIDDLE_PINCH)
                self.state = ControllerState.IDLE
            else:
                if self._last_scroll_y is not None:
                    dy_px = (self._last_scroll_y - reading.scroll_y) * self.screen_height
                    if abs(dy_px) >= self.config.scroll_deadzone_px:
                        self._scroll_accum += dy_px * self.config.scroll_gain
                        ticks = int(self._scroll_accum)
                        if ticks != 0:
                            self.mouse.scroll(0, ticks)
                            self._last_scroll_tick_time = now
                            self._scroll_accum -= ticks
                self._last_scroll_y = reading.scroll_y

        return self.state
