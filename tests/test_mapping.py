"""Unit tests for ScreenMapper and sensitivity scaling (mapping.py)."""

from __future__ import annotations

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
