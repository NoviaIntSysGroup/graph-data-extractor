from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from extractor.processing.pathfinding import TracerParams  # single source of truth

__all__ = ["AGENT_GUIDE", "TracerParams", "TickLabel", "LineInfo", "GraphAnalysis"]

# How an agent fills in a GraphAnalysis. Shown by both entry points: the
# trace_chart MCP tool description and the graph-tracer CLI's --help.
AGENT_GUIDE = """\
Look at the chart image and fill in the analysis from what you see. Read
every value, pixel coordinates included, from your own view of the image;
don't write code to inspect, measure or process it (checking the image's
size is fine). Estimates are enough: waypoints snap onto the line's color and
the human corrects the rest, so this should be quick.

- x_ticks, y_ticks: exactly 2 each, as far apart as possible, from clearly
  labeled axis ticks. Each is {"label": <exact tick text, shown to the human>,
  "value": <numeric data coordinate>, "pixel": [x, y]}, where pixel is the
  point where the tick mark meets its axis line.
- x_scale, y_scale: "linear" or "log". Inspect the axis, don't assume.
- lines: one entry per visible series: {"label": <series name>,
  "color": "#RRGGBB", "color_hint": <color as seen, e.g. "red dashed">,
  "waypoints": [[x, y], ...], plus optional per-line w_ridge/w_color/w_emb}.
  color is required: your estimate of the line's own color, taken from the
  line or its marker fill, never from a marker outline or error bar. Snapping
  and tracing follow it, so give lines of similar shades distinct values.
  waypoints are points on the line, in order along it. Give 2, its start
  and its end: the tracer follows the line between them, bends, peaks and
  valleys included. Add more only at the sharp corners of a jagged line
  (e.g. sawtooth). Extra points don't help, and each badly placed one pulls
  the trace off the line and costs the human a correction. Each waypoint
  snaps to the middle of a nearby patch of the line's color (a dot's or
  marker's center, or the line's centerline) within params.snap_radius
  (default 8 px). Where to put a waypoint:
    * Avoid only the regions where another trace is drawn over this line,
      hiding it. Your estimate can be 10 px off, so stay at least twice
      that distance from them.
    * Where this line is drawn on top, crossings and overlaps don't
      matter: place waypoints there as anywhere else.
    * Put the start and end waypoints at the line's true start and end.
      Pull one inwards along the line only if another trace covers the
      line there.
    * On a dotted or dashed line, put it on a dot or dash, not in a gap.
  Before finishing, check each waypoint against these rules and move any
  that break them.
  A CSS/SVG color keyword in color_hint (e.g. steelblue) sets the GUI swatch;
  use different keywords for lines of the same hue family.
  Charts usually mix styles, so per-line weights are the norm. Start from:
    Colored solid:         w_color=8-12, w_ridge=4-6,  w_emb=0
    Black solid:           w_ridge=10-15, w_color=0-1, w_emb=0
    Dashed, unique color:  w_color=8-12, w_ridge=4-6,  w_emb=0
    Dashed, shared color:  w_emb=8-10, w_color=0-2,    w_ridge=4-6
- params: set bright_ridges to true if the data lines are brighter than the
  background. The other fields (e.g. sigmas, color_sigma) rarely need changing.
- title, x_label, y_label: optional, from the chart if visible.

Pixel coordinates (tick pixel, waypoints) are in the original image's pixels,
origin top-left, not a resized preview: if your view is scaled, scale your
estimates to the real size. Both are optional, but each one saves the human a
click: the GUI pre-places them and the human accepts or corrects them. Give
them whenever you can see where the points are.

Minimal example:
    {"x_ticks": [{"label": "0", "value": 0, "pixel": [80, 410]},
                 {"label": "24", "value": 24, "pixel": [620, 410]}],
     "y_ticks": [{"label": "100", "value": 100, "pixel": [80, 300]},
                 {"label": "1000", "value": 1000, "pixel": [80, 60]}],
     "x_scale": "linear", "y_scale": "log",
     "lines": [{"label": "Revenue", "color": "#D62728", "color_hint": "red solid",
                "waypoints": [[82, 280], [618, 95]]}]}
"""


class TickLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    label: str
    value: float | None = Field(
        description=(
            "Numeric data coordinate of the tick. Always give it; null only in a "
            "file started without an agent, until the human types it in the GUI."
        ),
    )
    pixel: tuple[float, float] | None = Field(
        default=None,
        description=(
            "Optional [x, y] position of the tick mark where it meets its axis "
            "line, in the original image's pixels (origin top-left). If given, "
            "the GUI pre-places the tick and the human just accepts or corrects it."
        ),
    )
    # Set by the GUI; hidden from the agent's schema.
    origin: SkipJsonSchema[Literal["agent", "human"]] = Field(
        default="agent", description="Who placed `pixel`: a human pixel needs no re-approval."
    )


class LineInfo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str
    color: str | None = Field(
        default=None,
        pattern=r"^#[0-9A-Fa-f]{6}$",
        description=(
            "The line's own color as '#RRGGBB', estimated from the line or its "
            "marker fill. Always give it; snapping and tracing follow it. Null "
            "only for lines added in the GUI, which sample it at the waypoints."
        ),
    )
    color_hint: str = Field(
        description=(
            "Color as seen (e.g. 'red dashed'). Any CSS/SVG color keyword "
            "(e.g. steelblue, darkorange) sets the GUI swatch, else a "
            "fallback palette is used."
        )
    )
    waypoints: list[tuple[float, float]] | None = Field(
        default=None,
        description=(
            "Optional [x, y] points on the line, in order along it, in the "
            "original image's pixels (origin top-left): just start and end, plus "
            "the sharp corners only if the line is jagged. Each "
            "snaps onto the line's color within params.snap_radius; "
            "keep them clear of regions where another trace is drawn over this "
            "line. The GUI traces through them and the human accepts or corrects."
        ),
    )
    w_ridge: float | None = Field(
        default=None,
        description=(
            "Per-line override for params.w_ridge (falls back to it if unset). "
            "Higher (8-15) for crisp, high-contrast lines; lower (1-4) for faint/noisy."
        ),
    )
    w_color: float | None = Field(
        default=None,
        description=(
            "Per-line override for params.w_color (falls back to it if unset). "
            "Higher (6-12) for saturated colors; lower (0-2) for muted/grayscale."
        ),
    )
    w_emb: float | None = Field(
        default=None,
        description=(
            "Per-line override for params.w_emb (falls back to it if unset). Leave "
            "at 0 unless this line shares a color with another and differs only by "
            "style (solid/dashed) — the one case embeddings help. 5-10 when needed."
        ),
    )
    # Written by the GUI; hidden from the agent's schema.
    origin: SkipJsonSchema[Literal["agent", "human"]] = Field(
        default="agent",
        description="Who last set `waypoints`; a human line with a `trace` needs no re-approval.",
    )
    trace: SkipJsonSchema[list[tuple[float, float]] | None] = Field(
        default=None, description="Finished, simplified trace as [x, y] data values."
    )
    trace_pixels: SkipJsonSchema[list[tuple[int, int]] | None] = Field(
        default=None, description="`trace` as [x, y] image pixels, to redraw it on resume."
    )


class GraphAnalysis(BaseModel):
    model_config = ConfigDict(extra="forbid")

    x_ticks: list[TickLabel] = Field(
        min_length=2,
        max_length=2,
        description=(
            "Exactly 2, as far apart as possible, from clearly labeled axis "
            "ticks (not data lines). label is the exact tick text shown to "
            "the human as a click prompt; value is its numeric data coordinate."
        ),
    )
    y_ticks: list[TickLabel] = Field(
        min_length=2, max_length=2, description="Same rules as x_ticks, for the y axis."
    )
    x_scale: Literal["linear", "log"] = Field(
        default="linear", description="Inspect the axis, don't assume."
    )
    y_scale: Literal["linear", "log"] = Field(
        default="linear", description="Inspect the axis, don't assume."
    )
    lines: list[LineInfo]
    params: TracerParams = Field(default_factory=TracerParams)
    title: str = Field(default="", description="Optional, from the chart if visible.")
    x_label: str = Field(default="", description="Optional, from the chart if visible.")
    y_label: str = Field(default="", description="Optional, from the chart if visible.")

    @classmethod
    def blank(cls) -> GraphAnalysis:
        """An empty analysis for a GUI session without an agent: the human fills in everything."""
        def ticks() -> list[TickLabel]:
            return [TickLabel(label="", value=None, origin="human") for _ in range(2)]
        return cls(x_ticks=ticks(), y_ticks=ticks(), lines=[])

    @field_validator("title", "x_label", "y_label", mode="before")
    @classmethod
    def _null_to_empty(cls, v: str | None) -> str:
        """Accept null for these optional string fields, not just omission."""
        return v or ""

    @model_validator(mode="after")
    def _unique_line_labels(self) -> GraphAnalysis:
        """Line labels identify each line's trace, so they must be unique."""
        labels = [li.label for li in self.lines]
        duplicates = sorted({label for label in labels if labels.count(label) > 1})
        if duplicates:
            raise ValueError(f"line labels must be unique; repeated: {', '.join(duplicates)}")
        return self

    def agent_problems(self, width: int, height: int) -> list[str]:
        """What is wrong with an agent's analysis for a width x height image, beyond the schema.

        Not a validator: a human's saved file may hold these mid-edit (e.g. a value not typed yet).
        """
        problems = []
        for axis, ticks, scale in (("x", self.x_ticks, self.x_scale), ("y", self.y_ticks, self.y_scale)):
            for i, tick in enumerate(ticks):
                name = f"{axis}_ticks[{i}]"
                if tick.value is None:
                    problems.append(f"{name}.value is missing; give the tick's numeric value.")
                elif scale == "log" and tick.value <= 0:
                    problems.append(f"{name}.value is {tick.value:g}, but a log axis needs values > 0.")
                if tick.pixel is not None and not _inside(tick.pixel, width, height):
                    problems.append(f"{name}.pixel {list(tick.pixel)} is outside the {width}x{height} image.")
            if ticks[0].value is not None and ticks[0].value == ticks[1].value:
                problems.append(f"{axis}_ticks have the same value ({ticks[0].value:g}); use two different ticks.")
        for i, line in enumerate(self.lines):
            if line.color is None:
                problems.append(f"lines[{i}] ({line.label}) color is missing; give it as '#RRGGBB'.")
            outside = [list(p) for p in line.waypoints or [] if not _inside(p, width, height)]
            if outside:
                problems.append(
                    f"lines[{i}] ({line.label}) waypoints {outside} are outside the {width}x{height} image."
                )
        return problems


def _inside(point: tuple[float, float], width: int, height: int) -> bool:
    return 0 <= point[0] < width and 0 <= point[1] < height
