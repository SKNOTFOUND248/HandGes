"""Palm-normalised gesture classification with hysteresis and frame debounce.

Landmark indices (MediaPipe 21-point hand model):
    0: Wrist
    3: Thumb IP,   4: Thumb tip
    5: Index MCP,  6: Index PIP,  8: Index tip
    9: Middle MCP, 10: Middle PIP, 12: Middle tip
    14: Ring PIP,  16: Ring tip
    17: Pinky MCP, 18: Pinky PIP, 20: Pinky tip
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np


class Gesture(str, Enum):
    MOVE = "MOVE"
    INDEX_PINCH = "INDEX_PINCH"
    MIDDLE_PINCH = "MIDDLE_PINCH"
    SCROLL = "SCROLL"
    OPEN_PALM = "OPEN_PALM"
    FIST = "FIST"


@dataclass(frozen=True)
class GestureConfig:
    pinch_start_ratio: float = 0.30
    pinch_end_ratio: float = 0.44
    pinch_min_separation: float = 0.18
    deep_pinch_ratio: float = 0.22
    confirm_frames: int = 3
    pinch_confirm_frames: int = 2
    finger_extend_margin: float = 1.12
    thumb_extend_margin: float = 1.05


@dataclass(frozen=True)
class GestureReading:
    """Output of GestureClassifier.update() for a single frame."""

    gesture: Gesture          # Debounced (confirmed) gesture
    raw_gesture: Gesture      # Un-debounced gesture for the current frame
    palm_size: float
    index_pinch_ratio: float
    middle_pinch_ratio: float
    scroll_y: float           # Normalized y average of index & middle fingertips
    fingers_up: tuple[bool, bool, bool, bool, bool]  # thumb, index, middle, ring, pinky


def _dist2d(a: np.ndarray, b: np.ndarray) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


def pinch_ratio(landmarks: np.ndarray, tip_a: int, tip_b: int) -> float:
    """Distance between two landmarks divided by palm size dist(P0, P9)."""
    palm = _dist2d(landmarks[0], landmarks[9])
    if palm < 1e-6:
        return float("inf")
    return _dist2d(landmarks[tip_a], landmarks[tip_b]) / palm


class GestureClassifier:
    """Stateful classifier with pinch hysteresis and N-frame debounce."""

    def __init__(self, config: GestureConfig | None = None) -> None:
        self.config = config or GestureConfig()
        if not (0.0 < self.config.pinch_start_ratio < self.config.pinch_end_ratio):
            raise ValueError("Require 0 < pinch_start_ratio < pinch_end_ratio.")
        if self.config.confirm_frames < 1:
            raise ValueError("confirm_frames must be >= 1.")
        if self.config.pinch_confirm_frames < 1:
            raise ValueError("pinch_confirm_frames must be >= 1.")

        self._index_pinching: bool = False
        self._middle_pinching: bool = False
        self._confirmed: Gesture = Gesture.MOVE
        self._candidate: Gesture = Gesture.MOVE
        self._candidate_count: int = 0

    def reset(self) -> None:
        self._index_pinching = False
        self._middle_pinching = False
        self._confirmed = Gesture.MOVE
        self._candidate = Gesture.MOVE
        self._candidate_count = 0

    def _update_hysteresis(self, current: bool, ratio: float) -> bool:
        if current:
            return ratio <= self.config.pinch_end_ratio
        return ratio < self.config.pinch_start_ratio

    def _detect_fingers_up(
        self, landmarks: np.ndarray
    ) -> tuple[bool, bool, bool, bool, bool]:
        wrist = landmarks[0]
        pinky_mcp = landmarks[17]
        m = self.config.finger_extend_margin

        thumb_up = (
            _dist2d(landmarks[4], pinky_mcp)
            > _dist2d(landmarks[3], pinky_mcp) * self.config.thumb_extend_margin
        )
        index_up = _dist2d(landmarks[8], wrist) > _dist2d(landmarks[6], wrist) * m
        middle_up = _dist2d(landmarks[12], wrist) > _dist2d(landmarks[10], wrist) * m
        ring_up = _dist2d(landmarks[16], wrist) > _dist2d(landmarks[14], wrist) * m
        pinky_up = _dist2d(landmarks[20], wrist) > _dist2d(landmarks[18], wrist) * m
        return (thumb_up, index_up, middle_up, ring_up, pinky_up)

    def _classify_raw(
        self,
        index_pinch: bool,
        middle_pinch: bool,
        fingers_up: tuple[bool, bool, bool, bool, bool],
    ) -> Gesture:
        if index_pinch:
            return Gesture.INDEX_PINCH
        if middle_pinch:
            return Gesture.MIDDLE_PINCH

        thumb_up, index_up, middle_up, ring_up, pinky_up = fingers_up
        if thumb_up and index_up and middle_up and ring_up and pinky_up:
            return Gesture.OPEN_PALM
        if index_up and middle_up and not ring_up and not pinky_up:
            return Gesture.SCROLL
        if not index_up and not middle_up and not ring_up and not pinky_up:
            return Gesture.FIST
        return Gesture.MOVE

    def update(self, landmarks: np.ndarray) -> GestureReading:
        """Classify one frame's 21 hand landmarks with hysteresis & debounce."""
        palm = _dist2d(landmarks[0], landmarks[9])
        if palm < 1e-6:
            idx_r = float("inf")
            mid_r = float("inf")
        else:
            idx_r = _dist2d(landmarks[4], landmarks[8]) / palm
            mid_r = _dist2d(landmarks[4], landmarks[12]) / palm

        sep_min = self.config.pinch_min_separation
        if self._index_pinching:
            self._index_pinching = self._update_hysteresis(True, idx_r) and (mid_r - idx_r >= 0.05)
            self._middle_pinching = False
        elif self._middle_pinching:
            self._middle_pinching = self._update_hysteresis(True, mid_r) and (idx_r - mid_r >= 0.05)
            self._index_pinching = False
        else:
            # Guard against extreme 2D foreshortening glitches (e.g. tilted SCROLL hand).
            wrist = landmarks[0]
            idx_pip_d = _dist2d(landmarks[6], wrist)
            mid_pip_d = _dist2d(landmarks[10], wrist)
            idx_ext = _dist2d(landmarks[8], wrist) / idx_pip_d if idx_pip_d > 1e-6 else 0.0
            mid_ext = _dist2d(landmarks[12], wrist) / mid_pip_d if mid_pip_d > 1e-6 else 0.0
            distorted = idx_ext > 3.0 or mid_ext > 3.0

            if distorted:
                self._index_pinching = False
                self._middle_pinching = False
            else:
                # Requiring fingertip separation rejects closed-fist / overlapping false clicks.
                idx_start = idx_r < self.config.pinch_start_ratio and (mid_r - idx_r >= sep_min)
                mid_start = mid_r < self.config.pinch_start_ratio and (idx_r - mid_r >= sep_min)
                if idx_start and mid_start:
                    if idx_r <= mid_r:
                        self._index_pinching = True
                    else:
                        self._middle_pinching = True
                else:
                    self._index_pinching = idx_start
                    self._middle_pinching = mid_start

        fingers_up = self._detect_fingers_up(landmarks)
        raw = self._classify_raw(self._index_pinching, self._middle_pinching, fingers_up)

        if raw == self._confirmed:
            self._candidate = raw
            self._candidate_count = 0
        else:
            # Pinch already has hysteresis: confirm entry faster and release immediately
            # so quick left clicks feel crisp and never get swallowed.
            # Guard: right-click (MIDDLE_PINCH) never uses the 1-frame deep shortcut, and
            # leaving SCROLL for a pinch always requires full posture debounce so tilting
            # your hand while scrolling cannot fire accidental clicks.
            is_pinch_release = (
                self._confirmed in (Gesture.INDEX_PINCH, Gesture.MIDDLE_PINCH)
                and raw not in (Gesture.INDEX_PINCH, Gesture.MIDDLE_PINCH)
            )
            is_pinch_entry = raw in (Gesture.INDEX_PINCH, Gesture.MIDDLE_PINCH)
            is_deep_clean = (
                self._confirmed != Gesture.SCROLL
                and raw == Gesture.INDEX_PINCH
                and self.config.deep_pinch_ratio > 0
                and idx_r < self.config.deep_pinch_ratio
                and (mid_r - idx_r) >= 0.30
            )

            if is_pinch_release or is_deep_clean:
                needed = 1
            elif is_pinch_entry:
                needed = min(self.config.pinch_confirm_frames, self.config.confirm_frames)
            else:
                needed = self.config.confirm_frames

            if raw == self._candidate:
                self._candidate_count += 1
            else:
                self._candidate = raw
                self._candidate_count = 1

            if self._candidate_count >= needed:
                self._confirmed = raw
                self._candidate_count = 0

        # Use palm vertical center (wrist + middle MCP) instead of fingertips so
        # scrolling is jitter-free and curling a finger to click never looks like a scroll.
        scroll_y = (float(landmarks[0][1]) + float(landmarks[9][1])) * 0.5
        return GestureReading(
            gesture=self._confirmed,
            raw_gesture=raw,
            palm_size=palm,
            index_pinch_ratio=idx_r,
            middle_pinch_ratio=mid_r,
            scroll_y=scroll_y,
            fingers_up=fingers_up,
        )
