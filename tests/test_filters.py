"""Unit tests for One Euro filter (filters.py)."""

from __future__ import annotations

import math

import pytest

from filters import OneEuroFilter, OneEuroFilter2D


def test_first_sample_passthrough() -> None:
    f = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    assert not f.initialized
    assert f.filter(42.5, dt=0.033) == pytest.approx(42.5)
    assert f.initialized


def test_constant_signal_stays_constant() -> None:
    f = OneEuroFilter()
    for _ in range(30):
        out = f.filter(100.0, dt=1.0 / 30.0)
        assert out == pytest.approx(100.0)


def test_smooths_jitter_when_slow() -> None:
    f = OneEuroFilter(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    dt = 1.0 / 30.0
    samples = [100.0 + (2.0 if i % 2 == 0 else -2.0) for i in range(60)]
    outputs = [f.filter(s, dt) for s in samples]

    raw_std = math.sqrt(sum((s - 100.0) ** 2 for s in samples[20:]) / 40)
    flt_std = math.sqrt(sum((o - 100.0) ** 2 for o in outputs[20:]) / 40)
    assert flt_std < raw_std * 0.5


def test_tracks_fast_step_more_responsively_with_higher_beta() -> None:
    dt = 1.0 / 30.0
    f_low = OneEuroFilter(min_cutoff=1.0, beta=0.0, d_cutoff=1.0)
    f_high = OneEuroFilter(min_cutoff=1.0, beta=0.05, d_cutoff=1.0)

    for _ in range(10):
        f_low.filter(0.0, dt)
        f_high.filter(0.0, dt)

    low_after = f_low.filter(500.0, dt)
    high_after = f_high.filter(500.0, dt)
    assert high_after > low_after


def test_non_positive_dt_holds_previous_output() -> None:
    f = OneEuroFilter()
    assert f.filter(10.0, dt=0.033) == pytest.approx(10.0)
    assert f.filter(999.0, dt=0.0) == pytest.approx(10.0)
    assert f.filter(999.0, dt=-0.1) == pytest.approx(10.0)


def test_reset_reinitializes_state() -> None:
    f = OneEuroFilter()
    f.filter(10.0, dt=0.033)
    f.filter(20.0, dt=0.033)
    f.reset()
    assert not f.initialized
    assert f.filter(500.0, dt=0.033) == pytest.approx(500.0)


def test_filter_2d_with_timestamps_and_reset() -> None:
    f2 = OneEuroFilter2D(min_cutoff=1.0, beta=0.007, d_cutoff=1.0)
    assert f2.filter(100.0, 200.0, timestamp=1.0) == pytest.approx((100.0, 200.0))
    x1, y1 = f2.filter(200.0, 400.0, timestamp=1.033)
    assert 100.0 < x1 < 200.0
    assert 200.0 < y1 < 400.0

    f2.reset()
    assert f2.filter(50.0, 60.0, timestamp=5.0) == pytest.approx((50.0, 60.0))


def test_invalid_parameters_raise() -> None:
    with pytest.raises(ValueError):
        OneEuroFilter(min_cutoff=0.0)
    with pytest.raises(ValueError):
        OneEuroFilter(d_cutoff=-1.0)
    with pytest.raises(ValueError):
        OneEuroFilter(beta=-0.1)
    with pytest.raises(ValueError):
        OneEuroFilter2D().filter(1.0, 2.0)
