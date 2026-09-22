from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from extractor.processing.pathfinding import TracerParams  # single source of truth

__all__ = ["TracerParams", "TickLabel", "LineInfo", "GraphAnalysis"]


class TickLabel(BaseModel):
    label: str
    value: float


class LineInfo(BaseModel):
    label: str
    color_hint: str = Field(
        description=(
            "Color as seen (e.g. 'red dashed'). Any CSS/SVG color keyword "
            "(e.g. steelblue, darkorange) sets the GUI swatch, else a "
            "fallback palette is used."
        )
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


class GraphAnalysis(BaseModel):
    x_ticks: list[TickLabel] = Field(
        description=(
            "Exactly 2, as far apart as possible, from clearly labeled axis "
            "ticks (not data lines). label is the exact tick text shown to "
            "the human as a click prompt; value is its numeric data coordinate."
        )
    )
    y_ticks: list[TickLabel] = Field(
        description="Same rules as x_ticks, for the y axis."
    )
    x_scale: Literal["linear", "log"] = Field(
        default="linear", description="Inspect the axis, don't assume."
    )
    y_scale: Literal["linear", "log"] = Field(
        default="linear", description="Inspect the axis, don't assume."
    )
    lines: list[LineInfo]
    params: TracerParams
    title: str = Field(default="", description="Optional, from the chart if visible.")
    x_label: str = Field(default="", description="Optional, from the chart if visible.")
    y_label: str = Field(default="", description="Optional, from the chart if visible.")

    @field_validator("title", "x_label", "y_label", mode="before")
    @classmethod
    def _null_to_empty(cls, v: str | None) -> str:
        """Accept null for these optional string fields, not just omission."""
        return v or ""
