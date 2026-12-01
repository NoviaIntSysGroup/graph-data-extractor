"""trace_chart reports what is wrong with an agent's call before launching the GUI."""
from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest
from mcp.server.fastmcp.exceptions import ToolError

from extractor.mcp_server import mcp

FIXTURE = Path(__file__).parent / "fixtures" / "sharp_turns_chart.png"


def _tick(value, pixel=None):
    return {"label": str(value), "value": value, "pixel": pixel}


def _analysis(**overrides):
    return {
        "x_ticks": [_tick(0), _tick(10)],
        "y_ticks": [_tick(1), _tick(100)],
        "lines": [{"label": "A", "color_hint": "red"}],
        **overrides,
    }


def _call(image: Path, analysis: dict) -> str:
    """Call trace_chart and return its error message (the call must fail)."""
    with pytest.raises(ToolError) as e:
        asyncio.run(mcp.call_tool("trace_chart", {"image_path": str(image), "analysis": analysis}))
    return str(e.value)


@pytest.fixture
def image(tmp_path) -> Path:
    path = tmp_path / "chart.png"
    shutil.copy(FIXTURE, path)
    return path


def test_missing_image_is_reported_and_writes_no_file(tmp_path):
    message = _call(tmp_path / "missing.png", _analysis())
    assert "Cannot open image" in message
    assert list(tmp_path.iterdir()) == []


def test_misspelled_field_is_rejected(image):
    analysis = _analysis(lines=[{"label": "A", "color_hint": "red", "waypoint": [[1, 2]]}])
    assert "waypoint" in _call(image, analysis)


def test_duplicate_line_labels_are_rejected(image):
    lines = [{"label": "A", "color_hint": "red"}, {"label": "A", "color_hint": "blue"}]
    assert "repeated: A" in _call(image, _analysis(lines=lines))


def test_every_semantic_problem_is_listed_and_writes_no_file(image):
    analysis = _analysis(
        x_ticks=[_tick(5), _tick(5, pixel=[99999, 5])],
        y_ticks=[_tick(0), _tick(None)],
        y_scale="log",
        lines=[{"label": "A", "color_hint": "red", "waypoints": [[1, 1], [-3, 2]]}],
    )
    message = _call(image, analysis)
    for expected in (
        "x_ticks have the same value",
        "x_ticks[1].pixel [99999.0, 5.0] is outside",
        "y_ticks[0].value is 0, but a log axis needs values > 0",
        "y_ticks[1].value is missing",
        "lines[0] (A) waypoints [[-3.0, 2.0]] are outside",
        "lines[0] (A) color is missing",
    ):
        assert expected in message
    assert not image.with_name("chart_analysis.json").exists()


def test_invalid_resumed_file_is_reported(image):
    image.with_name("chart_analysis.json").write_text('{"x_ticks": 1}', encoding="utf-8")
    assert "is invalid" in _call(image, _analysis())
