import os
import subprocess
import sys
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from extractor.schema import GraphAnalysis

mcp = FastMCP(
    "graph-tracer",
    instructions=(
        "Use trace_chart to extract data series from a chart image. "
        "Inspect the image yourself to fill in all fields of GraphAnalysis."
    ),
)


@mcp.tool()
def trace_chart(
    image_path: str,
    analysis: GraphAnalysis,
    output_path: str | None = None,
) -> str:
    """Launch the interactive graph tracer for a chart image.

    Ask for the image path if not given; don't guess it. Inspect the image
    and fill every field of `analysis` below. Treat this docstring as the
    full contract — don't rely on the parameter schema alone, some MCP
    clients don't resolve nested object schemas.

    - x_ticks, y_ticks: exactly 2 each, as far apart as possible, from
      clearly labeled axis ticks.
      Each is {"label": <exact tick text, shown to the human as a click
      prompt>, "value": <numeric data coordinate>}.
    - x_scale, y_scale: "linear" or "log" — inspect the axis, don't assume.
    - lines: one entry per visible series: {"label": <series name>,
      "color_hint": <color as seen, e.g. "red dashed">, plus optional
      per-line w_ridge/w_color/w_emb overrides — see matrix below}. A
      CSS/SVG color keyword in color_hint (e.g. steelblue) sets the GUI
      swatch; anything else falls back to a default palette.
      Charts usually mix styles, so per-line overrides are the norm, not
      the exception. Use this matrix as a starting point, then adjust
      per-field:
        Colored solid:         w_color=8-12, w_ridge=4-6,  w_emb=0
        Black solid:           w_ridge=10-15, w_color=0-1, w_emb=0
        Dashed, unique color:  w_color=8-12, w_ridge=4-6,  w_emb=0
        Dashed, shared color:  w_emb=8-10, w_color=0-2,    w_ridge=4-6
    - params.bright_ridges: set by inspecting the image — true if data
      lines are brighter than the background, false (default) if they're
      darker. It's the only field of params worth setting here: 
      every other TracerParams field is CLI-only and ignored here.
    - title, x_label, y_label: optional, from the chart if visible.

    Minimal example:
        {"x_ticks": [{"label": "0", "value": 0}, {"label": "24", "value": 24}],
         "y_ticks": [{"label": "100", "value": 100}, {"label": "1000", "value": 1000}],
         "x_scale": "linear", "y_scale": "log",
         "lines": [{"label": "Revenue", "color_hint": "red solid"}],
         "params": {}}

    Opens an interactive window: the human clicks the 2 x-ticks then the 2
    y-ticks, then waypoints along each line, then saves the CSV.
    """
    path = Path(image_path)
    out = output_path or str(path.with_name(path.stem + "_traces.csv"))
    p = analysis.params

    def _build_line_arg(line):
        """Build a line arg with optional per-line weight overrides."""
        arg = f"{line.label}:{line.color_hint}"
        if line.w_ridge is not None:
            arg += f":w_ridge={line.w_ridge}"
        if line.w_color is not None:
            arg += f":w_color={line.w_color}"
        if line.w_emb is not None:
            arg += f":w_emb={line.w_emb}"
        return arg

    cmd = [
        sys.executable, "-m", "extractor.cli",
        "--image", str(path),
        "--x-ticks", *[f"{t.label}:{t.value}" for t in analysis.x_ticks],
        "--y-ticks", *[f"{t.label}:{t.value}" for t in analysis.y_ticks],
        "--x-scale", analysis.x_scale,
        "--y-scale", analysis.y_scale,
        "--lines",   *[_build_line_arg(line) for line in analysis.lines],
        "--output",  out,
        *(["--title",   analysis.title]   if analysis.title   else []),
        *(["--x-label", analysis.x_label] if analysis.x_label else []),
        *(["--y-label", analysis.y_label] if analysis.y_label else []),
        "--w-ridge",     str(p.w_ridge),
        "--w-color",     str(p.w_color),
        "--w-emb",       str(p.w_emb),
    ]
    if p.bright_ridges:
        cmd.append("--bright-ridges")

    kwargs: dict = {}
    if os.name == "nt":
        # On Windows the MCP server has no console, which prevents child
        # processes from accessing the interactive desktop and showing windows.
        # CREATE_NEW_CONSOLE gives desktop access; STARTUPINFO hides the
        # console window so only the Qt tracing window is visible.
        si = subprocess.STARTUPINFO()
        si.dwFlags |= subprocess.STARTF_USESHOWWINDOW
        si.wShowWindow = 0  # SW_HIDE
        kwargs["creationflags"] = subprocess.CREATE_NEW_CONSOLE
        kwargs["startupinfo"] = si

    try:
        proc = subprocess.Popen(cmd, **kwargs)
    except Exception as e:
        return f"Failed to launch graph-tracer.\nExecutable: {cmd[0]}\nError: {e}"
    try:
        proc.wait(timeout=5)
        return f"graph-tracer exited unexpectedly (code {proc.returncode})."
    except subprocess.TimeoutExpired:
        return f"Launched. Output will be saved to: {out}"


def main() -> None:
    mcp.run()
