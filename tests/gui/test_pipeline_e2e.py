"""End-to-end test: synthetic image -> trace -> calibrate -> analysis trace -> CSV,
with known pixel<->data correspondence, verifying the saved values against ground truth.
"""
from __future__ import annotations

import csv

import numpy as np
import pytest

from extractor.gui.app import store_traces, write_csv
from extractor.processing.pathfinding import TracerParams
from extractor.processing.tracer import build_cache, trace
from extractor.schema import GraphAnalysis, LineInfo, TickLabel

H = W = 80  # image is square: a perfect diagonal has row == col at every point


def _diagonal_line_image() -> np.ndarray:
    """White background with a 1px black line from (0, 0) to (H-1, W-1)."""
    img = np.full((H, W, 3), 255, dtype=np.uint8)
    for row in range(H):
        img[row, row] = 0
    return img


# Calibration: x = 10 * col (0 -> 0, 79 -> 790); y = 1000 - 10 * row (0 -> 1000,
# 79 -> 210). Since the drawn line has row == col, every point on it must
# satisfy x + y == 1000 in data space, regardless of the column value.
X_CALIB = ((0, 0.0), (W - 1, 790.0))
Y_CALIB = ((0, 1000.0), (H - 1, 210.0))
EXPECTED_SUM = 1000.0


def test_calibrate_trace_and_save_recovers_known_data_values(tmp_path):
    image = _diagonal_line_image()
    params = TracerParams(w_ridge=8.0, w_color=0.0, w_emb=0.0, bright_ridges=False)
    cache = build_cache(image, params)

    waypoints = [(1, 1), (H - 2, W - 2)]
    result = trace(image, waypoints, params, cache=cache)
    assert result.path.shape[0] > 0
    traced = {"GDP": result.path}

    analysis = GraphAnalysis(
        x_ticks=[TickLabel(label="x0", value=X_CALIB[0][1], pixel=(X_CALIB[0][0], H - 1)),
                 TickLabel(label="x1", value=X_CALIB[1][1], pixel=(X_CALIB[1][0], H - 1))],
        y_ticks=[TickLabel(label="y0", value=Y_CALIB[0][1], pixel=(0, Y_CALIB[0][0])),
                 TickLabel(label="y1", value=Y_CALIB[1][1], pixel=(0, Y_CALIB[1][0]))],
        x_scale="linear",
        y_scale="linear",
        lines=[LineInfo(label="GDP", color_hint="black")],
        params=params,
        title="Test Chart",
        x_label="Year",
        y_label="Index",
    )

    store_traces(analysis, traced)
    line = GraphAnalysis.model_validate_json(analysis.model_dump_json()).lines[0]
    assert line.trace_pixels == [(int(c), int(r)) for r, c in result.path]
    assert len(line.trace) == len(result.path)

    out_path = tmp_path / "traced.csv"
    write_csv(out_path, analysis, image_path="fake.png")

    with open(out_path, newline="", encoding="utf-8") as f:
        lines = f.readlines()
    comments = [ln for ln in lines if ln.startswith("#")]
    assert any("title: Test Chart" in c for c in comments)
    assert any("x_scale: linear" in c for c in comments)

    rows = list(csv.reader(ln for ln in lines if not ln.startswith("#")))
    header, data_rows = rows[0], rows[1:]
    assert header == ["line", "x", "y"]
    assert len(data_rows) == len(result.path)

    xs, ys = [], []
    for label, x_str, y_str in data_rows:
        assert label == "GDP"
        x, y = float(x_str), float(y_str)
        # A traced pixel a few rows/cols off the true diagonal (see the
        # tolerance in TestTraceLinesFollowsActualLine) shifts x and y by
        # equal and opposite amounts, so their sum stays close to 1000.
        assert x + y == pytest.approx(EXPECTED_SUM, abs=40)
        xs.append(x)
        ys.append(y)

    # The recovered series actually spans the chart, not a degenerate point.
    assert min(xs) < 40
    assert max(xs) > 750
    assert min(ys) < 250
    assert max(ys) > 950


def test_blank_analysis_round_trips_and_stays_untraced_until_values_are_typed():
    analysis = GraphAnalysis.blank()
    analysis.lines.append(LineInfo(label="L", color_hint="", origin="human"))
    for tick, pixel in zip((*analysis.x_ticks, *analysis.y_ticks), ((0, 79), (79, 79), (0, 79), (0, 0)), strict=True):
        tick.pixel = pixel
    path = np.array([(1, 1), (78, 78)])

    store_traces(analysis, {"L": path})
    assert analysis.lines[0].trace is None
    assert analysis.lines[0].trace_pixels == [(1, 1), (78, 78)]

    for tick, value in zip((*analysis.x_ticks, *analysis.y_ticks), (0, 79, 0, 79), strict=True):
        tick.value = value
    store_traces(analysis, {"L": path})
    reloaded = GraphAnalysis.model_validate_json(analysis.model_dump_json())
    assert reloaded.lines[0].trace == [(1.0, 78.0), (78.0, 1.0)]
