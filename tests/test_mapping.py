"""Unit tests for ScreenMapper and sensitivity scaling (mapping.py)."""

from __future__ import annotations

import numpy as np
import pytest

from mapping import ControlBox, ScreenBounds, ScreenMapper


def _make_mapper(sensitivity: float = 1.0) -> ScreenMapper:
    mapper = ScreenMapper(
        box=ControlBox(x_min=0.15, x_max=0.85, y_min=0.15, y_max=0.85),
        sensitivity=sensitivity,
        dpi_aware=False,
    )
    mapper.bounds = ScreenBounds(left=0, top=0, width=1001, height=501)
    return mapper


def test_default_sensitivity_maps_box_edges_to_screen_edges() -> None:
    m = _make_mapper(sensitivity=1.0)
    assert m.map_point(0.15, 0.15) == pytest.approx((0.0, 0.0))
    assert m.map_point(0.50, 0.50) == pytest.approx((500.0, 250.0))
    assert m.map_point(0.85, 0.85) == pytest.approx((1000.0, 500.0))


def test_higher_sensitivity_requires_less_hand_movement() -> None:
    # sensitivity=2.0 -> half the displacement reaches the screen edge
    m = _make_mapper(sensitivity=2.0)
    assert m.map_point(0.50, 0.50) == pytest.approx((500.0, 250.0))
    # 0.50 + 0.175 = 0.675 (halfway from center to 0.85) -> right edge
    assert m.map_point(0.675, 0.50) == pytest.approx((1000.0, 250.0))
    assert m.map_point(0.325, 0.50) == pytest.approx((0.0, 250.0))


def test_lower_sensitivity_requires_more_hand_movement() -> None:
    # sensitivity=0.5 -> reaching old edge (0.85) only goes halfway from center to edge (0.75)
    m = _make_mapper(sensitivity=0.5)
    x, y = m.map_point(0.85, 0.50)
    assert x == pytest.approx(750.0)
    assert y == pytest.approx(250.0)


def test_invalid_sensitivity_raises() -> None:
    with pytest.raises(ValueError):
        ScreenMapper(sensitivity=0.0, dpi_aware=False)
    with pytest.raises(ValueError):
        ScreenMapper(sensitivity=-1.5, dpi_aware=False)


def test_palm_centroid_averages_jitter_and_rejects_spike() -> None:
    m = ScreenMapper(anchor_mode="palm_centroid", max_jump_norm=0.20, dpi_aware=False)
    lms = np.full((21, 3), 0.5, dtype=np.float32)
    # Single noisy landmark shifts by +0.10, centroid moves far less (0.30 weight)
    lms[5] = [0.60, 0.50, 0.0]
    ax, ay = m.extract_anchor(lms)
    assert ax == pytest.approx(0.53, abs=1e-4)
    assert ay == pytest.approx(0.50, abs=1e-4)

    # Single-frame blur teleport spike is rejected
    spike = np.full((21, 3), 0.90, dtype=np.float32)
    sx, sy = m.extract_anchor(spike)
    assert sx == pytest.approx(0.53, abs=1e-4)
    assert sy == pytest.approx(0.50, abs=1e-4)


def test_acceleration_curve_finer_center_and_exact_corners() -> None:
    m_lin = _make_mapper(sensitivity=1.0)
    m_acc = ScreenMapper(
        box=ControlBox(x_min=0.15, x_max=0.85, y_min=0.15, y_max=0.85),
        sensitivity=1.0,
        accel_strength=0.5,
        dpi_aware=False,
    )
    m_acc.bounds = ScreenBounds(left=0, top=0, width=1001, height=501)

    # Exact center and corners preserved
    assert m_acc.map_point(0.50, 0.50) == pytest.approx((500.0, 250.0))
    assert m_acc.map_point(0.15, 0.15) == pytest.approx((0.0, 0.0))
    assert m_acc.map_point(0.85, 0.85) == pytest.approx((1000.0, 500.0))

    # Near center (20% displacement): accel moves less -> finer precision!
    lin_x, _ = m_lin.map_point(0.57, 0.50)
    acc_x, _ = m_acc.map_point(0.57, 0.50)
    assert abs(acc_x - 500.0) < abs(lin_x - 500.0)
