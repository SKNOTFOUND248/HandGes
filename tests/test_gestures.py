"""Unit tests for palm-normalized gestures (gestures.py) and state machine (controller.py)."""

from __future__ import annotations

import numpy as np
import pytest
from pynput.mouse import Button

from controller import ControllerConfig, ControllerState, HandMouseController
from gestures import Gesture, GestureClassifier, GestureConfig, pinch_ratio


def _base_hand(scale: float = 1.0, offset: tuple[float, float] = (0.5, 0.7)) -> np.ndarray:
    """Create a synthetic upright 21-point hand with palm size dist(P0, P9) == 0.2 * scale."""
    ox, oy = offset
    pts = np.zeros((21, 3), dtype=np.float32)

    def set_pt(idx: int, dx: float, dy: float) -> None:
        pts[idx] = [ox + dx * scale, oy + dy * scale, 0.0]

    # Wrist and palm
    set_pt(0, 0.00, 0.00)
    set_pt(1, -0.06, -0.04)
    set_pt(2, -0.10, -0.09)
    set_pt(3, -0.13, -0.14)
    set_pt(4, -0.16, -0.18)  # thumb tip (extended away from pinky MCP 17)

    # Index finger (extended up)
    set_pt(5, -0.06, -0.19)
    set_pt(6, -0.06, -0.26)
    set_pt(7, -0.06, -0.32)
    set_pt(8, -0.06, -0.38)

    # Middle finger (extended up, P9 defines palm size = 0.20)
    set_pt(9, 0.00, -0.20)
    set_pt(10, 0.00, -0.28)
    set_pt(11, 0.00, -0.35)
    set_pt(12, 0.00, -0.41)

    # Ring finger (curled by default)
    set_pt(13, 0.05, -0.18)
    set_pt(14, 0.05, -0.24)
    set_pt(15, 0.05, -0.20)
    set_pt(16, 0.05, -0.17)

    # Pinky finger (curled by default)
    set_pt(17, 0.10, -0.16)
    set_pt(18, 0.10, -0.21)
    set_pt(19, 0.10, -0.18)
    set_pt(20, 0.10, -0.15)
    return pts


def _open_palm(scale: float = 1.0) -> np.ndarray:
    pts = _base_hand(scale=scale)
    ox, oy = 0.5, 0.7
    pts[15] = [ox + 0.05 * scale, oy - 0.30 * scale, 0.0]
    pts[16] = [ox + 0.05 * scale, oy - 0.36 * scale, 0.0]
    pts[19] = [ox + 0.10 * scale, oy - 0.26 * scale, 0.0]
    pts[20] = [ox + 0.10 * scale, oy - 0.31 * scale, 0.0]
    return pts


def _with_pinch(tip: int, ratio: float, scale: float = 1.0) -> np.ndarray:
    pts = _base_hand(scale=scale)
    palm = 0.20 * scale
    dx = -ratio * palm if tip == 8 else ratio * palm
    pts[4] = pts[tip] + np.array([dx, 0.0, 0.0], dtype=np.float32)
    return pts


def test_pinch_ratio_is_scale_invariant() -> None:
    small = _with_pinch(8, ratio=0.20, scale=0.5)
    large = _with_pinch(8, ratio=0.20, scale=1.8)
    assert pinch_ratio(small, 4, 8) == pytest.approx(0.20, abs=1e-4)
    assert pinch_ratio(large, 4, 8) == pytest.approx(0.20, abs=1e-4)


def test_pinch_hysteresis_prevents_flicker() -> None:
    clf = GestureClassifier(
        GestureConfig(pinch_start_ratio=0.25, pinch_end_ratio=0.40, confirm_frames=1)
    )
    # Between 0.25 and 0.40 while unpinched -> stays unpinched
    r = clf.update(_with_pinch(8, 0.32))
    assert r.gesture == Gesture.SCROLL  # base hand has index + middle up

    # Below 0.25 -> starts pinch
    r = clf.update(_with_pinch(8, 0.22))
    assert r.gesture == Gesture.INDEX_PINCH

    # Inside hysteresis band (0.32 <= 0.40) -> stays pinched
    r = clf.update(_with_pinch(8, 0.32))
    assert r.gesture == Gesture.INDEX_PINCH

    # Above 0.40 -> releases pinch
    r = clf.update(_with_pinch(8, 0.45))
    assert r.gesture != Gesture.INDEX_PINCH


def test_pinch_confirms_in_two_frames_and_releases_immediately() -> None:
    clf = GestureClassifier(GestureConfig(confirm_frames=3, pinch_confirm_frames=2, deep_pinch_ratio=0.0))
    pinch = _with_pinch(8, 0.15)
    assert clf.update(pinch).gesture == Gesture.MOVE
    assert clf.update(pinch).gesture == Gesture.INDEX_PINCH
    # Immediate release (1 frame above end ratio) for crisp clicks
    assert clf.update(_open_palm()).gesture != Gesture.INDEX_PINCH


def test_deep_clean_pinch_triggers_immediately_and_closed_fist_is_rejected() -> None:
    clf = GestureClassifier(
        GestureConfig(confirm_frames=3, pinch_confirm_frames=2, pinch_min_separation=0.18, deep_pinch_ratio=0.22)
    )
    # Deep clean index pinch (far from middle) confirms in 1 frame
    assert clf.update(_with_pinch(8, 0.15)).gesture == Gesture.INDEX_PINCH
    clf.reset()

    # Closed-fist ambiguity (both thumb-index and thumb-middle very close) is rejected
    fist = _base_hand()
    fist[8] = fist[4] + np.array([0.036, 0.0, 0.0], dtype=np.float32)   # idx_r = 0.18
    fist[12] = fist[4] + np.array([0.044, 0.0, 0.0], dtype=np.float32)  # mid_r = 0.22
    assert clf.update(fist).gesture != Gesture.INDEX_PINCH
    assert clf.update(fist).gesture != Gesture.MIDDLE_PINCH


def test_posture_debounce_requires_three_consecutive_frames() -> None:
    clf = GestureClassifier(GestureConfig(confirm_frames=3, pinch_confirm_frames=2))
    palm = _open_palm()
    assert clf.update(palm).gesture == Gesture.MOVE
    assert clf.update(palm).gesture == Gesture.MOVE
    assert clf.update(palm).gesture == Gesture.OPEN_PALM


def test_scroll_and_open_palm_classification() -> None:
    clf = GestureClassifier(GestureConfig(confirm_frames=1))
    assert clf.update(_base_hand()).gesture == Gesture.SCROLL
    assert clf.update(_open_palm()).gesture == Gesture.OPEN_PALM


def test_middle_pinch_triggers_when_not_index_pinching() -> None:
    clf = GestureClassifier(GestureConfig(confirm_frames=1))
    r = clf.update(_with_pinch(12, 0.15))
    assert r.gesture == Gesture.MIDDLE_PINCH


class _FakeMouse:
    def __init__(self) -> None:
        self.position = (0, 0)
        self.events: list[tuple] = []

    def click(self, button, count=1) -> None:
        self.events.append(("click", button, count))

    def press(self, button) -> None:
        self.events.append(("press", button))

    def release(self, button) -> None:
        self.events.append(("release", button))

    def scroll(self, dx, dy) -> None:
        self.events.append(("scroll", dx, dy))


def test_controller_quick_pinch_clicks_without_cursor_drift() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(drag_hold_s=0.55, drag_move_px=45.0, click_settle_s=0.0, click_hold_s=0.03),
        mouse=mouse,
    )
    clf = GestureClassifier(GestureConfig(confirm_frames=1))

    # Move cursor to (100, 100)
    ctl.update((100.0, 100.0), clf.update(_with_pinch(8, 0.15)), now=1.00)
    assert ctl.state == ControllerState.PINCHED
    assert mouse.position == (100, 100)

    # Slight jitter while pinched stays frozen
    ctl.update((104.0, 103.0), clf.update(_with_pinch(8, 0.15)), now=1.10)
    assert mouse.position == (100, 100)
    assert ctl.state == ControllerState.PINCHED

    # Release quickly -> real press + release left click at frozen pos
    ctl.update((104.0, 103.0), clf.update(_open_palm()), now=1.20)
    assert ctl.state == ControllerState.IDLE
    assert mouse.events == [("press", Button.left), ("release", Button.left)]


def test_controller_steady_long_pinch_still_clicks_instead_of_dragging() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(drag_hold_s=0.55, drag_min_move_px=15.0, drag_move_px=45.0, click_settle_s=0.0, click_hold_s=0.0),
        mouse=mouse,
    )
    clf = GestureClassifier(GestureConfig(confirm_frames=1))

    # Hold steady on a taskbar icon for 0.8 s with only 4 px tremor -> MUST click, NOT drag!
    ctl.update((1300.0, 1050.0), clf.update(_with_pinch(8, 0.15)), now=0.0)
    ctl.update((1304.0, 1050.0), clf.update(_with_pinch(8, 0.15)), now=0.80)
    assert ctl.state == ControllerState.PINCHED
    ctl.update((1304.0, 1050.0), clf.update(_open_palm()), now=0.85)
    assert ctl.state == ControllerState.IDLE
    assert ("click", Button.left, 1) in mouse.events


def test_controller_drag_and_hand_loss_releases_button() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(ControllerConfig(drag_hold_s=0.35, drag_min_move_px=15.0), mouse=mouse)
    clf = GestureClassifier(GestureConfig(confirm_frames=1))

    ctl.update((50.0, 50.0), clf.update(_with_pinch(8, 0.15)), now=0.0)
    ctl.update((75.0, 50.0), clf.update(_with_pinch(8, 0.15)), now=0.40)
    assert ctl.state == ControllerState.DRAG
    assert ("press", Button.left) in mouse.events

    ctl.on_hand_lost()
    assert ctl.state == ControllerState.IDLE
    assert ("release", Button.left) in mouse.events


def test_controller_right_click_latches() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(mouse=mouse)
    clf = GestureClassifier(GestureConfig(confirm_frames=1))

    reading = clf.update(_with_pinch(12, 0.15))
    ctl.update((10.0, 20.0), reading, now=0.0)
    ctl.update((10.0, 20.0), reading, now=0.1)
    assert mouse.events.count(("click", Button.right, 1)) == 1


def test_controller_open_palm_toggles_pause() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(ControllerConfig(pause_hold_s=1.0), mouse=mouse)
    clf = GestureClassifier(GestureConfig(confirm_frames=1))
    palm = clf.update(_open_palm())

    ctl.update((0.0, 0.0), palm, now=0.0)
    assert not ctl.paused
    ctl.update((0.0, 0.0), palm, now=1.05)
    assert ctl.paused
    # Holding longer should not immediately toggle back
    ctl.update((0.0, 0.0), palm, now=2.50)
    assert ctl.paused

    # Releasing and holding again resumes
    ctl.update((0.0, 0.0), clf.update(_base_hand()), now=2.60)
    ctl.update((0.0, 0.0), palm, now=3.00)
    ctl.update((0.0, 0.0), palm, now=4.05)
    assert not ctl.paused


def test_controller_pre_pinch_damping_and_disabled_palm_pause() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(
            enable_palm_pause=False,
            pre_pinch_ratio=0.36,
            pre_pinch_damping=0.25,
            pause_hold_s=0.5,
        ),
        mouse=mouse,
        direct_move=False,
    )
    clf = GestureClassifier(GestureConfig(confirm_frames=1))

    # Open palm never pauses when disabled
    palm = clf.update(_open_palm())
    ctl.update((100.0, 100.0), palm, now=0.0)
    ctl.update((100.0, 100.0), palm, now=2.0)
    assert not ctl.paused

    # Pre-pinch approaching index tip applies damping
    from gestures import GestureReading
    approaching = GestureReading(
        gesture=Gesture.MOVE,
        raw_gesture=Gesture.MOVE,
        palm_size=0.2,
        index_pinch_ratio=0.30,
        middle_pinch_ratio=0.80,
        scroll_y=0.3,
        fingers_up=(True, True, True, False, False),
    )
    ctl.update((120.0, 130.0), approaching, now=2.1)
    target, damping = ctl.get_cursor_target()
    assert target == (120.0, 130.0)
    assert damping == pytest.approx(0.25)


def test_controller_small_twitch_still_left_clicks_at_frozen_pos() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(drag_hold_s=0.55, drag_move_px=45.0, click_settle_s=0.0, click_hold_s=0.0),
        mouse=mouse,
        direct_move=False,
    )
    clf = GestureClassifier(GestureConfig(confirm_frames=1, pinch_confirm_frames=1))

    ctl.update((200.0, 300.0), clf.update(_with_pinch(8, 0.15)), now=1.00)
    assert ctl.state == ControllerState.PINCHED
    # 22 px twitch while pinching (< 35 px drag threshold) stays PINCHED
    ctl.update((222.0, 300.0), clf.update(_with_pinch(8, 0.15)), now=1.15)
    assert ctl.state == ControllerState.PINCHED
    # Releasing fires left click snapped strictly to the frozen start position
    ctl.update((222.0, 300.0), clf.update(_open_palm()), now=1.22)
    assert ctl.state == ControllerState.IDLE
    assert mouse.position == (200, 300)
    assert ("click", Button.left, 1) in mouse.events


def test_controller_scroll_exit_blocks_accidental_clicks_during_cooldown() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(ControllerConfig(scroll_exit_cooldown_s=0.45), mouse=mouse)
    clf = GestureClassifier(GestureConfig(confirm_frames=1, pinch_confirm_frames=1))

    # Enter SCROLL and actually scroll vertically so cooldown arms
    r1 = clf.update(_base_hand())
    ctl.update((50.0, 60.0), r1, now=0.0)
    assert ctl.state == ControllerState.SCROLL
    scrolled_hand = _base_hand()
    scrolled_hand[:, 1] -= 0.08
    ctl.update((50.0, 60.0), clf.update(scrolled_hand), now=0.05)
    assert any(ev[0] == "scroll" for ev in mouse.events)

    # Sudden middle pinch immediately after active scrolling must NOT right-click
    ctl.update((55.0, 65.0), clf.update(_with_pinch(12, 0.15)), now=0.1)
    assert ctl.state == ControllerState.IDLE
    assert ("click", Button.right, 1) not in mouse.events

    # Release and index pinch inside cooldown window must NOT start a click/pinch either
    ctl.update((55.0, 65.0), clf.update(_open_palm()), now=0.2)
    ctl.update((55.0, 65.0), clf.update(_with_pinch(8, 0.15)), now=0.3)
    assert ctl.state == ControllerState.IDLE

    # After cooldown expires, middle pinch right-clicks normally
    ctl.update((55.0, 65.0), clf.update(_open_palm()), now=0.58)
    ctl.update((55.0, 65.0), clf.update(_with_pinch(12, 0.15)), now=0.65)
    assert mouse.events.count(("click", Button.right, 1)) == 1


def _closed_fist() -> np.ndarray:
    pts = _base_hand()
    # Curl index and middle tips back below their PIP joints; bring thumb close too
    ox, oy = 0.5, 0.7
    pts[7] = [ox - 0.06, oy - 0.22, 0.0]
    pts[8] = [ox - 0.06, oy - 0.19, 0.0]
    pts[11] = [ox + 0.00, oy - 0.23, 0.0]
    pts[12] = [ox + 0.00, oy - 0.20, 0.0]
    # Keep thumb close to both index & middle (classic closed fist)
    pts[4] = [ox - 0.03, oy - 0.19, 0.0]
    return pts


def test_fist_classifies_and_recenters_cursor_to_middle() -> None:
    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(enable_fist_recenter=True),
        screen_height=1080,
        screen_center=(960.0, 540.0),
        mouse=mouse,
    )
    clf = GestureClassifier(GestureConfig(confirm_frames=1, pinch_confirm_frames=1))

    # First drag briefly, then close hand into fist
    ctl.update((200.0, 150.0), clf.update(_with_pinch(8, 0.15)), now=0.0)
    ctl.update((250.0, 150.0), clf.update(_with_pinch(8, 0.15)), now=0.6)
    assert ctl.state == ControllerState.DRAG

    fist_reading = clf.update(_closed_fist())
    assert fist_reading.gesture == Gesture.FIST
    ctl.update((100.0, 900.0), fist_reading, now=0.7)
    assert ctl.state == ControllerState.IDLE
    assert ("release", Button.left) in mouse.events
    assert mouse.position == (960, 540)

    # Continuing to hold fist ignores further hand movement
    ctl.update((10.0, 10.0), fist_reading, now=0.9)
    assert mouse.position == (960, 540)

    # Opening hand resumes tracking immediately
    ctl.update((400.0, 300.0), clf.update(_open_palm()), now=1.1)
    assert mouse.position == (400, 300)


def test_open_palm_swipe_up_and_down_fire_discrete_scroll_with_cooldown() -> None:
    from gestures import GestureReading

    mouse = _FakeMouse()
    ctl = HandMouseController(
        ControllerConfig(
            enable_swipe=True,
            swipe_mode="scroll",
            swipe_scroll_ticks=1,
            swipe_min_distance=0.13,
            swipe_min_speed=0.65,
            swipe_cooldown_s=0.65,
            pause_hold_s=1.5,
        ),
        mouse=mouse,
    )

    def palm_at(y: float) -> GestureReading:
        return GestureReading(
            gesture=Gesture.OPEN_PALM,
            raw_gesture=Gesture.OPEN_PALM,
            palm_size=0.25,
            index_pinch_ratio=1.2,
            middle_pinch_ratio=1.3,
            scroll_y=y,
            fingers_up=(True, True, True, True, True),
        )

    # Quick flick UP (y decreases: 0.65 -> 0.45 in 0.15 s) -> scroll +1
    ctl.update((500.0, 500.0), palm_at(0.65), now=0.00)
    ctl.update((500.0, 500.0), palm_at(0.45), now=0.15)
    assert mouse.events == [("scroll", 0, 1)]
    assert not ctl.paused

    # Return stroke downward inside cooldown MUST NOT fire swipe down
    ctl.update((500.0, 500.0), palm_at(0.45), now=0.25)
    ctl.update((500.0, 500.0), palm_at(0.70), now=0.40)
    assert mouse.events == [("scroll", 0, 1)]

    # After cooldown expires, quick flick DOWN (y increases: 0.40 -> 0.62) -> scroll -1
    ctl.update((500.0, 500.0), palm_at(0.40), now=1.00)
    ctl.update((500.0, 500.0), palm_at(0.62), now=1.15)
    assert mouse.events == [("scroll", 0, 1), ("scroll", 0, -1)]


def test_open_palm_swipe_arrow_mode_taps_up_and_down_keys() -> None:
    from pynput.keyboard import Key
    from gestures import GestureReading

    class _FakeKeyboard:
        def __init__(self) -> None:
            self.taps: list = []

        def tap(self, key) -> None:
            self.taps.append(key)

    kb = _FakeKeyboard()
    ctl = HandMouseController(
        ControllerConfig(enable_swipe=True, swipe_mode="arrow", swipe_cooldown_s=0.5),
        mouse=_FakeMouse(),
        keyboard=kb,
    )

    def palm_at(y: float) -> GestureReading:
        return GestureReading(
            gesture=Gesture.OPEN_PALM,
            raw_gesture=Gesture.OPEN_PALM,
            palm_size=0.25,
            index_pinch_ratio=1.2,
            middle_pinch_ratio=1.3,
            scroll_y=y,
            fingers_up=(True, True, True, True, True),
        )

    ctl.update((500.0, 500.0), palm_at(0.40), now=0.00)
    ctl.update((500.0, 500.0), palm_at(0.65), now=0.15)
    assert kb.taps == [Key.down]

    ctl.update((500.0, 500.0), palm_at(0.65), now=0.80)
    ctl.update((500.0, 500.0), palm_at(0.40), now=0.95)
    assert kb.taps == [Key.down, Key.up]
