<p align="center">
    <picture>
        <source media="(max-width: 600px)" srcset="images/workflow_narrow.svg">
        <img src="images/workflow.svg" alt="chart image -> agent VLM places calibration ticks and waypoints -> MCP tracer traces the lines -> save to an x/y table" width="800">
    </picture>
</p>

<h2 align="center"> Easy data extraction from graphs </h2>

<div align="center">


[![Ruff Lint](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/lint.yml/badge.svg)](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/lint.yml)
[![Unit Tests](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/tests.yml/badge.svg)](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/tests.yml)


![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

</div>

<div align="center">

`graph-tracer` extracts data from chart images. A vision-capable agent inspects the chart and fills in everything: calibration ticks and their pixel positions, line waypoints, and tracing parameters. The tool traces the curves through the waypoints using a combination of ridge detection, color similarity, and patch embeddings, and a human accepts or corrects each tick and line.

</div>


## Features

- **Agent → human handoff**: a vision-capable agent inspects the chart and places the calibration ticks and line waypoints and sets the tracing parameters; a human just accepts or corrects each one.
- **Automatic curve tracing** combining ridge detection, color similarity, and optional patch embeddings, so a few waypoints per line are enough. Waypoints snap onto the line, so the agent's estimates need not be exact.
- **Two entry points**: an MCP server (`trace_chart`) for an agent to call directly, or a CLI that takes an analysis JSON file.
- **One file per image**: the human's edits and each finished line's simplified trace are saved back into the analysis JSON, so it holds everything about the image and work can be continued later.
- **Optional CSV export** of the traces with a metadata header, readable via `pandas.read_csv(..., comment='#')`.

## Requirements

- Python 3.12+
- [uv](https://docs.astral.sh/uv/) — Python package/env manager
- A desktop environment — the tracer opens an interactive Qt window

## Installation

```bash
git clone https://github.com/NoviaIntSysGroup/graph-data-extractor.git
cd graph-data-extractor
uv sync
```

## Quick start

### By hand

Run the tracer with just the image:

```bash
uv run graph-tracer --image example_graph.png
```

The window starts blank and you do everything yourself: for each tick, click it and type its value into the X1/X2/Y1/Y2 field (in either order), then **+ Add line** (last row of the step list) for each series and click its waypoints to trace it (a line row's **✕** deletes the line and its trace). Everything is saved to `example_graph_analysis.json` next to the image (`<image_stem>_analysis.json`, or `--analysis`): the ticks, lines and parameters, plus each finished line's `trace` (simplified `[x, y]` data values) and `trace_pixels` (the same points in image pixels). Running the same command again resumes the work. The **Export CSV** button additionally writes the traces to `<image_stem>_traces.csv` (or `--output`).

### Agent-driven

The equivalent agentic workflow has a vision-capable agent prefill that same JSON, so the human only validates. Register the [MCP server](#mcp-server) and tell the agent to trace `path/to/image`: it inspects the chart, writes the analysis (tick values and pixel positions, line waypoints, tracing parameters) and launches the tracer. The window opens with every tick and line pre-placed, and the human presses Enter to accept each one or clicks to correct it.

---

## MCP server

The package ships a [Model Context Protocol](https://modelcontextprotocol.io) server that exposes a single `trace_chart` tool. An agent with vision capability calls it with the analysis as structured arguments; the server writes it to `<image_stem>_analysis.json` next to the image and launches the tracer with it. If that file already exists, the human's saved work is resumed instead. Before launching, the server checks the call and returns an error listing every problem: an image it can't open, unknown fields (e.g. a misspelled `waypoint`), missing line colors, missing or equal tick values, values ≤ 0 on a log axis, duplicate line labels, pixels outside the image, or an invalid resumed file. If the tracer window crashes on startup, its error output is returned too.

### Claude Code

Register the server at user scope with an absolute `--directory` so `uv` can find the project regardless of the session's own working directory:

```bash
claude mcp add graph-tracer --scope user -- uv --directory /absolute/path/to/graph-data-extractor run graph-tracer-mcp
```

On Windows, use the full backslash path, e.g. `C:\Users\you\graph-data-extractor`. The server is then available from any session, in any directory.

### Claude Desktop

Claude Desktop does not inherit your shell PATH and doesn't run from the repo directory, so it needs an absolute path to the `graph-tracer-mcp` script inside this project's virtual environment. Add this to your `claude_desktop_config.json`:

- macOS: `~/Library/Application Support/Claude/claude_desktop_config.json`
- Windows: `%APPDATA%\Claude\claude_desktop_config.json`
- Linux: `~/.config/Claude/claude_desktop_config.json`

```json
{
  "mcpServers": {
    "graph-tracer": {
      "command": "/absolute/path/to/graph-data-extractor/.venv/bin/graph-tracer-mcp",
      "args": []
    }
  }
}
```

On Windows, use the `.exe` under `.venv\Scripts` instead, e.g. `C:\\Users\\you\\graph-data-extractor\\.venv\\Scripts\\graph-tracer-mcp.exe` (JSON needs backslashes escaped). Restart Claude Desktop after editing the file.

---

## Tracing pipeline

1. **Ridge detection** — multiscale Hessian analysis produces a ridge strength map
2. **Coarse pass** — Dijkstra on the patch grid, fusing ridge + color + embedding costs; MST connects all waypoints
3. **Fine pass** — Dijkstra at full pixel resolution within a corridor around the coarse path
4. **Simplification** — optional RDP or Visvalingam-Whyatt point reduction

---

## Parameters reference

The analysis JSON (`GraphAnalysis` in `schema.py`) holds everything below. `uv run graph-tracer --schema` prints the full schema.

### Calibration

Every traced pixel is converted to a data value by linear interpolation between two ticks per axis. `x_ticks`/`y_ticks` each hold two `{"label", "value", "pixel"}` entries:

- `label` — text shown to the human in the click prompt (e.g. `"1990"` → *"click the tick labeled 1990"*); should match what's printed on the axis.
- `value` — the numeric data coordinate at that tick.
- `pixel` — optional `[x, y]` position of the tick mark on its axis line (original image pixels, origin top-left). The GUI pre-places the tick, marked with `?`; the human presses Enter to accept it or clicks to correct it.

Pick ticks as far apart as possible for a more accurate fit, use ones whose value you can read unambiguously, and stay on the axis grid line rather than a data line.

`x_scale`/`y_scale` select `linear` (default, evenly spaced values) or `log` (powers of 10, decades, frequency bands, ...) — always set explicitly rather than relying on the default.

### Lines

`lines` holds one entry per data series:

```json
{"label": "GDP", "color": "#1F77B4", "color_hint": "blue solid", "waypoints": [[80, 300], [600, 180]], "w_ridge": 8, "w_color": 5}
```

- `label` — series name, written to the CSV export.
- `color` — the line's own color as `"#RRGGBB"`; waypoint snapping and the color cost follow it. Required from an agent calling `trace_chart`; lines without it (added in the GUI) sample the color at their waypoints.
- `color_hint` — free-text description (e.g. `"red dashed"`); any CSS/SVG color keyword (e.g. `steelblue`, `darkorange`) sets the GUI swatch, otherwise a fallback palette color is assigned by line order.
- `waypoints` — optional `[x, y]` points on the line, in order along it (original image pixels, origin top-left): just the start and the end, plus the sharp corners only where the line is jagged. When the tracer opens, each agent-placed waypoint snaps to the middle of a nearby patch of the line's `color` (a dot's or marker's center, or the line's centerline) within `params.snap_radius` (default 8 px; 0 disables), so waypoints should stay clear of places where another line is drawn over this one. Clicked points stay exactly where they are put, as do waypoints of lines without a `color`. The GUI traces through them as soon as the line is reached; the human presses Enter to accept, or clicks/undoes waypoints to correct it.
- per-line weights (`w_ridge`, `w_color`, `w_emb`) override the matching field in `params` for that line only; omit to inherit it. `color_sigma` and `bright_ridges` apply to every line uniformly and have no per-line override.

**Weight selection by line type:**

| Line type | w_ridge | w_color | w_emb |
|-----------|---------|---------|-------|
| Black solid | 10–15 | 0–1 | 0 |
| Colored solid | 4–6 | 8–12 | 0 |
| Dotted/dashed, unique color | 4–6 | 8–12 | 0 |
| Dotted/dashed, shares a color | 4–6 | 0–2 | 8–10 |

`w_emb` runs an extra ResNet forward pass over the whole image the first time any line needs it — leave it at 0 unless a line falls in the last row above.

### Tracing parameters (`params`)

All optional; omit `params` entirely to use the defaults.

| Field | Default | Description |
|-------|---------|-------------|
| `w_ridge` | 3 | Ridge attraction weight (0–20); see line-type table above for tuning. |
| `w_color` | 3 | Color similarity attraction weight (0–20); see line-type table above for tuning. |
| `w_emb` | 0 | Patch-embedding attraction weight, coarse pass only (0–20); see line-type table above for tuning. |
| `color_sigma` | 0.3 | Gaussian bandwidth for color similarity in HSV-cylinder space. Lower separates similar colors better, higher tolerates faded or noisy lines. |
| `sigmas` | [1, 2, 4, 8] | Gaussian scales for ridge detection. Each value targets lines of approximately that width in pixels. Use smaller values for thin sharp lines, larger for thick or blurry ones. |
| `bright_ridges` | false | Set for bright lines on a dark background. Default detects dark lines on a light background (typical for charts). |
| `snap_radius` | 8 px | Agent waypoints snap onto the line's color within this radius when the tracer opens (0 disables). |
| `linear_only` | false | Skip ridge/color tracing and connect waypoints with straight segments. |
| `band_width` | 2 | Corridor margin around coarse path in patches |
| `use_visvalingam` | true | Visvalingam-Whyatt simplification |
| `visvalingam_min_area` | 100 px² | Minimum triangle area to keep |
| `use_rdp` | true | Ramer-Douglas-Peucker simplification |
| `rdp_epsilon` | 2.5 px | Max deviation from simplified polyline |
| `resnet_layer` | 3 | ResNet-50 layer to embed from: 2 (finer, 8px cells), 3, or 4 (coarser, 32px cells) |
| `device` | cpu | Torch device, e.g. `cuda` |

`band_width`, `use_rdp`, `use_visvalingam`, and `resnet_layer` are fine at their defaults unless tracing quality suggests otherwise.

### Metadata (written to the CSV export's header)

`title`, `x_label` and `y_label` are optional top-level fields.

---

## Repository layout

```
src/extractor/
├── schema.py       # Agent/human contract: GraphAnalysis, TickLabel, LineInfo
├── cli.py          # `graph-tracer` entry point — loads the analysis JSON, launches the GUI
├── mcp_server.py   # `graph-tracer-mcp` entry point — the trace_chart tool
├── gui/            # Interactive Qt window: calibrate -> trace -> save wizard
└── processing/     # Ridge detection, embeddings, pathfinding — no UI code
tests/
```

## Development

```bash
uv sync
uv run pytest
uv run ruff check .
```

Qt widgets aren't unit tested directly; `gui/app.py`'s save pipeline and `gui/calibration.py`'s coordinate transform are tested headlessly instead.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for commit message and branch naming conventions.
