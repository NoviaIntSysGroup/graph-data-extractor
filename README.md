<p align="center">
    <img src="images/logo.png" alt="graph-data-extractor logo" width="256px" >   
</p>

<h2 align="center"> Easy data extraction from graphs </h2>

<div align="center">


[![Ruff Lint](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/lint.yml/badge.svg)](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/lint.yml)
[![Unit Tests](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/tests.yml/badge.svg)](https://github.com/NoviaIntSysGroup/graph-data-extractor/actions/workflows/tests.yml)


![Python](https://img.shields.io/badge/python-3.12%2B-blue)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

</div>

<div align="center">

`graph-tracer` extracts data from chart images. A vision-capable agent inspects the chart and sets the calibration ticks and tracing parameters; a human then clicks the calibration ticks and line waypoints, and the tool traces the curves automatically using a combination of ridge detection, color similarity, and patch embeddings.

</div>


## Features

- **Agent → human handoff**: a vision-capable agent inspects the chart and sets calibration ticks and tracing parameters; a human just clicks the points.
- **Automatic curve tracing** combining ridge detection, color similarity, and optional patch embeddings, so a handful of waypoint clicks is enough.
- **Two entry points**: an MCP server (`trace_chart`) for an agent to call directly, or a scriptable CLI for manual/agent-generated commands.
- **CSV export** with a metadata header, readable via `pandas.read_csv(..., comment='#')`.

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

<details open>
<summary>bash</summary>

```bash
uv run graph-tracer \
  --image example_graph.png \
  --x-ticks "0:0" "24:24" \
  --y-ticks "100:100" "1000:1000" \
  --x-scale linear --y-scale log \
  --x-label "Months since launch" --y-label "Value" --title "Startup Growth Metrics" \
  --lines "Revenue:red solid:w_ridge=5:w_color=8" \
          "Defect rate:blue solid:w_ridge=5:w_color=8" \
          "Active users:blue dashed:w_ridge=5:w_color=1:w_emb=9"
```

</details>

<details>
<summary>PowerShell</summary>

```powershell
uv run graph-tracer `
  --image example_graph.png `
  --x-ticks "0:0" "24:24" `
  --y-ticks "100:100" "1000:1000" `
  --x-scale linear --y-scale log `
  --x-label "Months since launch" --y-label "Value" --title "Startup Growth Metrics" `
  --lines "Revenue:red solid:w_ridge=5:w_color=8" `
          "Defect rate:blue solid:w_ridge=5:w_color=8" `
          "Active users:blue dashed:w_ridge=5:w_color=1:w_emb=9"
```

</details>

This opens the interactive window where a human clicks the calibration ticks and line waypoints, then saves the CSV. The intended workflow, though, is agent-driven: register the [MCP server](#mcp-server) so a vision-capable agent can inspect the chart, set every flag above itself, and launch the tracer pre-configured — the user just tells the agent to trace `path/to/image`, then clicks.

---

## MCP server

The package ships a [Model Context Protocol](https://modelcontextprotocol.io) server that exposes a single `trace_chart` tool. An agent with vision capability can call it directly — no manual flag-setting required.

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

### Calibration

Every traced pixel is converted to a data value by linear interpolation between two clicks per axis. `--x-ticks`/`--y-ticks` each take two `"label:value"` pairs:

- `label` — text shown to the human in the click prompt (e.g. `"1990"` → *"click the tick labeled 1990"*); should match what's printed on the axis.
- `value` — the numeric data coordinate at that tick.

Pick ticks as far apart as possible for a more accurate fit, use ones whose value you can read unambiguously, and stay on the axis grid line rather than a data line.

`--x-scale`/`--y-scale` select `linear` (default, evenly spaced values) or `log` (powers of 10, decades, frequency bands, ...) — always set explicitly rather than relying on the default.

### Lines

`--lines` takes one entry per data series: `"label:color_hint[:param=value]*"`, e.g.:

```bash
--lines "GDP:blue solid:w_ridge=8:w_color=5" "Inflation:red dashed:w_emb=9:w_color=1"
```

- `label` — series name, written to the CSV column header.
- `color_hint` — free-text description (e.g. `"red dashed"`); any CSS/SVG color keyword (e.g. `steelblue`, `darkorange`) sets the GUI swatch, otherwise a fallback palette color is assigned by line order.
- per-line params (`w_ridge`, `w_color`, `w_emb`) override the matching global flag below for that line only; omit to inherit the global value. `--color-sigma` and `--bright-ridges` apply to every line uniformly and have no per-line override.

**Weight selection by line type:**

| Line type | w_ridge | w_color | w_emb |
|-----------|---------|---------|-------|
| Black solid | 10–15 | 0–1 | 0 |
| Colored solid | 4–6 | 8–12 | 0 |
| Dotted/dashed, unique color | 4–6 | 8–12 | 0 |
| Dotted/dashed, shares a color | 4–6 | 0–2 | 8–10 |

`w_emb` runs an extra ResNet forward pass over the whole image the first time any line needs it — leave it at 0 unless a line falls in the last row above.

### Cost weights

| Flag | Default | Description |
|------|---------|-------------|
| `--w-ridge` | 3 | Ridge attraction weight (0–20); see line-type table above for tuning. |
| `--w-color` | 3 | Color similarity attraction weight (0–20); see line-type table above for tuning. |
| `--w-emb` | 0 | Patch-embedding attraction weight, coarse pass only (0–20); see line-type table above for tuning. |
| `--color-sigma` | 0.3 | Gaussian bandwidth for color similarity in HSV-cylinder space. Lower for vivid saturated colors, higher for muted/pastel. |

### Ridge detection

| Flag | Default | Description |
|------|---------|-------------|
| `--sigmas` | 1 2 4 8 | Gaussian scales for ridge detection. Each value targets lines of approximately that width in pixels. Use smaller values for thin sharp lines, larger for thick or blurry ones. |
| `--bright-ridges` | off | Set for bright lines on a dark background. Default detects dark lines on a light background (typical for charts). |

### Pathfinding

| Flag | Default | Description |
|------|---------|-------------|
| `--band-width` | 2 | Corridor margin around coarse path in patches |

### Path simplification

| Flag | Default | Description |
|------|---------|-------------|
| `--use-visvalingam` / `--no-use-visvalingam` | on | Visvalingam-Whyatt simplification |
| `--visvalingam-min-area` | 100 px² | Minimum triangle area to keep |
| `--use-rdp` / `--no-use-rdp` | on | Ramer-Douglas-Peucker simplification |
| `--rdp-epsilon` | 2.5 px | Max deviation from simplified polyline |

### Embedding

| Flag | Default | Description |
|------|---------|-------------|
| `--resnet-layer` | 3 | ResNet-50 layer to embed from: 2 (finer, 8px cells), 3, or 4 (coarser, 32px cells) |
| `--device` | cpu | Torch device, e.g. `cuda` |

### Metadata (written to CSV header)

| Flag | Description |
|------|-------------|
| `--title` | Chart title |
| `--x-label` | X-axis label |
| `--y-label` | Y-axis label |

`--band-width`, `--use-rdp`, `--use-visvalingam`, and `--resnet-layer` are fine at their defaults unless tracing quality suggests otherwise.

---

## Repository layout

```
src/extractor/
├── schema.py       # Agent/human contract: GraphAnalysis, TickLabel, LineInfo
├── cli.py          # `graph-tracer` entry point — parses flags, launches the GUI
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
