# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Rules

1. Don't assume. Don't hide confusion. Surface tradeoffs.
2. Minimum code that solves the problem. Nothing speculative.
3. Touch only what you must. Clean up only your own mess.
4. Do not preserve backwards compatibility, optimize for the long run.
5. Comments and docstrings say what the code does, nothing else. A function docstring is
   5 lines max, preferably shorter; most are one. 20 lines max everywhere else.
6. Stay inside the repo. Never search, read, or write outside the working directory.
7. Follow [CONTRIBUTING.md](CONTRIBUTING.md) for commit message and branch naming conventions.

## Human-first architecture

1. Optimize for a human reader unfamiliar with the implementation.
   Minimize the context they must hold in their head.

2. Optimize for locality of understanding. Code read together should
   usually live together. A cohesive larger module is preferable to many
   tiny modules that must be mentally reassembled.

3. Every abstraction must remove more cognitive load than it introduces.
   Avoid one-use interfaces, factories, wrappers, helpers and extension
   points.

4. Organize primarily around domain concepts and execution flows, not
   technical categories or design patterns. Preserve a top-down reading
   path where practical.

5. Before finishing, trace the primary workflow as a human debugger would.
   Remove unnecessary files, hops, indirection and concepts. The goal is
   not minimum LOC; it is minimum complexity required to understand the
   system.

## Commands

This project uses `uv` for dependency management. All Python commands should be prefixed with `uv run`.

```bash
# Run the graph-tracer CLI (extract data series from a chart image) — see README.md Quick start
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

```bash
# Run tests (no Qt widget tests; gui/app.py's save pipeline and gui/calibration.py are tested headlessly)
uv run pytest
```

```bash
# Lint (ruff)
uv run ruff check .
```

## Architecture

The driving layer (`schema.py`, `cli.py`, `mcp_server.py`, `gui/`) drives `processing/` — no UI code in the processing layer.

**`src/extractor/schema.py`** — The agent/human contract: `GraphAnalysis`, `TickLabel`, `LineInfo` (re-exports `TracerParams` from `processing/pathfinding.py`, its single source of truth).

**`src/extractor/cli.py`** — Production CLI entry point (`graph-tracer`). Parses agent-supplied flags into a `GraphAnalysis`, then launches `gui.app.TracingApp`.

**`src/extractor/mcp_server.py`** — MCP entry point (`trace_chart` tool). Builds the same CLI invocation and launches it as a subprocess (the GUI needs its own console/desktop access, notably on Windows).

**`src/extractor/gui/`** — The interactive Qt window. Human clicks calibration ticks and waypoints; tool writes CSV. The `PathfindingCache` is built lazily on first trace (after the second waypoint click) so the window appears immediately on startup.
- `app.py` — `TracingApp`: the calibrate → trace → save wizard (state machine, panel UI, step list, CSV export).
- `image_view.py` — `ImageView`: the chart view + loupe magnifier, self-contained.
- `calibration.py` — `axis_value()`/`to_data()`: the pixel↔data coordinate transform (linear/log), pure and unit-tested.

**`src/extractor/processing/`** — Shared computation, no UI.
- `tracer.py` — `build_cache()` + `trace()`: the entry point into pathfinding.
- `pathfinding.py` — `TracerParams`, `PathfindingCache`, `trace_lines()`: two-pass Dijkstra + optional simplification
- `ridge.py` — `multiscale_hessian_ridge(sigmas, bright_ridges)`: ridge strength map. `sigmas` controls which line thicknesses are detected; `bright_ridges` flips the polarity.
- `embeddings.py` — `EmbeddingState` and `ResNetEmbedder` (ResNet-50 layer 2/3/4 patch embeddings)

---

## Intended use case

**Agent → Human handoff workflow:** an agent (vision-capable) inspects the chart image, chooses `TracerParams` and calibration ticks/line labels, then launches `graph-tracer` (CLI) or calls `trace_chart` (MCP). Either way, a human then takes over in the GUI: clicks the four calibration ticks, clicks waypoints on each line, and saves the CSV.

This is the primary design driver for `schema.py`/`cli.py`/`mcp_server.py`: get an agent's parameters into a `GraphAnalysis` with minimal human input. Optimize for **agent→human handoff**, not backwards compatibility or manual CLI usage.

Parameter-selection guidance for agents (what `--w-ridge`, `--w-color`, etc. should be set to for a given chart) lives in the CLI's own `--help` text and in `mcp_server.py`'s `trace_chart` docstring, not in this file — an agent driving the installed CLI or MCP server won't have this file in context. Keep those two in sync with `TracerParams` when it changes.
