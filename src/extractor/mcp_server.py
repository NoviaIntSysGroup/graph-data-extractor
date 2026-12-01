import os
import subprocess
import sys
import tempfile
from pathlib import Path

from mcp.server.fastmcp import FastMCP
from PIL import Image
from pydantic import ValidationError

from extractor.schema import AGENT_GUIDE, GraphAnalysis

mcp = FastMCP(
    "graph-tracer",
    instructions="Use trace_chart to extract data series from a chart image.",
)

_DESCRIPTION = f"""\
Launch the interactive graph tracer for a chart image.

Ask for the image path if not given; don't guess it. Treat this description
as the full contract; don't rely on the parameter schema alone, some MCP
clients don't resolve nested object schemas.

{AGENT_GUIDE}
The analysis is saved next to the image as <image_stem>_analysis.json, the one
file holding everything about the image: the GUI overwrites it with the
human's edits and adds each finished line's simplified trace as "trace"
([x, y] data values). If that file already exists, the human's saved work is
resumed and the analysis you pass is ignored; delete the file to start over.

Before launching, the analysis is checked against the image (unknown fields,
missing line colors, missing or equal tick values, values <= 0 on a log
axis, duplicate line labels, pixels outside the image); an error lists every
problem found, so fix them all and call again.

Opens an interactive window: the human accepts or corrects the 4 calibration
ticks and each line's waypoints, and can optionally export the traces as CSV.
"""


@mcp.tool(description=_DESCRIPTION, structured_output=False)
def trace_chart(
    image_path: str,
    analysis: GraphAnalysis,
    output_path: str | None = None,
) -> str:
    path = Path(image_path)
    try:
        with Image.open(path) as img:
            width, height = img.size
    except Exception as e:
        raise ValueError(f"Cannot open image {path}: {e}") from e

    out = output_path or str(path.with_name(path.stem + "_traces.csv"))
    analysis_file = path.with_name(path.stem + "_analysis.json")
    resumed = analysis_file.exists()
    if resumed:
        try:
            GraphAnalysis.model_validate_json(analysis_file.read_text(encoding="utf-8"))
        except ValidationError as e:
            raise ValueError(
                f"The existing {analysis_file} (the human's saved work, resumed instead of "
                f"your analysis) is invalid:\n{e}\nAsk the user whether to fix or delete it."
            ) from e
    else:
        problems = analysis.agent_problems(width, height)
        if problems:
            raise ValueError("Fix the analysis and call again:\n- " + "\n- ".join(problems))
        analysis_file.write_text(analysis.model_dump_json(indent=2), encoding="utf-8")

    cmd = [
        sys.executable, "-m", "extractor.cli",
        "--image", str(path),
        "--analysis", str(analysis_file),
        "--output", out,
    ]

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

    # stderr goes to a temp file, not a pipe: nobody reads a pipe once the GUI outlives this call.
    # Closing our handle is safe: the GUI keeps its own inherited one.
    # stdin/stdout must not be the MCP protocol pipes: on Windows the GUI's Python hangs at
    # startup on a pipe this server has a pending read on, and its output would corrupt the protocol.
    with tempfile.TemporaryFile() as stderr:
        try:
            proc = subprocess.Popen(
                cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=stderr, **kwargs
            )
        except Exception as e:
            raise ValueError(f"Failed to launch graph-tracer.\nExecutable: {cmd[0]}\nError: {e}") from e
        try:
            proc.wait(timeout=5)
            stderr.seek(0)
            tail = "\n".join(stderr.read().decode(errors="replace").strip().splitlines()[-15:])
            raise ValueError(f"graph-tracer exited unexpectedly (code {proc.returncode}):\n{tail}")
        except subprocess.TimeoutExpired:
            pass
    note = (
        f"Resumed the existing {analysis_file}; the analysis you passed was not used. "
        "Delete that file and call again to start over."
        if resumed else f"Analysis saved to: {analysis_file}"
    )
    return (
        f"Launched. {note}\nThe human's edits and finished traces are saved into it; "
        f"an optional CSV export goes to: {out}"
    )


def main() -> None:
    mcp.run()
