"""Pixel-to-data coordinate transform for a calibrated axis.

Each axis is anchored by two (pixel, data-value) points the human clicked;
`axis_value` interpolates between them, linearly or logarithmically. Pure
functions, no Qt dependency, so the transform is testable on its own.
"""
from __future__ import annotations

import math

CalibPoint = tuple[float, float]  # (pixel coordinate, data value)


def axis_value(pixel: float, p0: CalibPoint, p1: CalibPoint, scale: str) -> float:
    """Interpolate `pixel` to a data value between two calibration points."""
    (c0, v0), (c1, v1) = p0, p1
    if c1 == c0:
        return v0
    if scale == "log":
        l0, l1 = math.log(v0), math.log(v1)
        return math.exp(l0 + (pixel - c0) * (l1 - l0) / (c1 - c0))
    return v0 + (pixel - c0) * (v1 - v0) / (c1 - c0)


def to_data(
    col: float,
    row: float,
    x_calib: tuple[CalibPoint, CalibPoint],
    y_calib: tuple[CalibPoint, CalibPoint],
    x_scale: str,
    y_scale: str,
) -> tuple[float, float]:
    """Map a (col, row) pixel to (x, y) data values via each axis's calibration."""
    x = axis_value(col, *x_calib, x_scale)
    y = axis_value(row, *y_calib, y_scale)
    return x, y
