"""Tests for the pure pixel<->data coordinate transform in gui/calibration.py."""
from __future__ import annotations

import pytest

from extractor.gui.calibration import axis_value, to_data


def test_axis_value_linear_interpolates_between_endpoints():
    assert axis_value(150, (100, 0.0), (200, 100.0), "linear") == pytest.approx(50.0)


def test_axis_value_linear_extrapolates_beyond_endpoints():
    assert axis_value(300, (100, 0.0), (200, 100.0), "linear") == pytest.approx(200.0)


def test_axis_value_log_interpolates_geometrically():
    # Midpoint pixel between ticks at 1 and 100 (log scale) maps to their
    # geometric mean, 10 — not the arithmetic mean a linear scale would give.
    assert axis_value(150, (100, 1.0), (200, 100.0), "log") == pytest.approx(10.0)


def test_axis_value_returns_v0_when_calibration_pixels_coincide():
    assert axis_value(999, (100, 5.0), (100, 5.0), "linear") == 5.0


def test_to_data_maps_each_axis_independently():
    x, y = to_data(
        col=150, row=150,
        x_calib=((100, 0.0), (200, 100.0)),
        y_calib=((100, 1.0), (200, 100.0)),
        x_scale="linear", y_scale="log",
    )
    assert x == pytest.approx(50.0)
    assert y == pytest.approx(10.0)
