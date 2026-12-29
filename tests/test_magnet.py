"""Unit tests for magnetic target pull math (magnet.py) and HUD state (hud.py)."""

from __future__ import annotations

import pytest

from hud import CursorHud
from magnet import apply_magnet_pull


def test_magnet_pull_none_or_outside_radius_leaves_pos_unchanged() -> None:
    pos, snapped = apply_magnet_pull((100.0, 100.0), None, strength=0.5, radius_px=30.0)
    assert pos == (100.0, 100.0)
    assert not snapped

    pos2, snapped2 = apply_magnet_pull((100.0, 100.0), (200.0, 100.0), strength=0.5, radius_px=30.0)
    assert pos2 == (100.0, 100.0)
    assert not snapped2


def test_magnet_pull_attracts_smoothly_toward_target_center() -> None:
    pos, snapped = apply_magnet_pull((100.0, 100.0), (120.0, 100.0), strength=0.5, radius_px=40.0)
    assert snapped
    assert 100.0 < pos[0] < 120.0
    assert pos[1] == pytest.approx(100.0)


def test_magnet_pull_stronger_closer_to_center() -> None:
    near_pos, _ = apply_magnet_pull((110.0, 100.0), (120.0, 100.0), strength=0.5, radius_px=40.0)
    far_pos, _ = apply_magnet_pull((90.0, 100.0), (120.0, 100.0), strength=0.5, radius_px=40.0)
    near_frac = (near_pos[0] - 110.0) / 10.0
    far_frac = (far_pos[0] - 90.0) / 30.0
    assert near_frac > far_frac


def test_hud_state_updates_and_flash_work_headlessly() -> None:
    hud = CursorHud(enabled=False)
    hud.update(visible=True, x=320, y=240, pinch_progress=0.75, state="IDLE", snapped=True)
    hud.flash("left", duration_s=0.2)
    hud.hide()
