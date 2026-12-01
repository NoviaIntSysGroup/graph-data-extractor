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
uv run graph-tracer --image example_graph.png --analysis example_graph_analysis.json
uv run graph-tracer --schema   # print the GraphAnalysis JSON schema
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

**`src/extractor/schema.py`** — The agent/human contract: `GraphAnalysis`, `TickLabel`, `LineInfo`, plus `AGENT_GUIDE` on how an agent fills them in (re-exports `TracerParams` from `processing/pathfinding.py`, its single source of truth).

**`src/extractor/cli.py`** — Production CLI entry point (`graph-tracer`). Loads an analysis JSON into a `GraphAnalysis` (`--analysis`, default `<image_stem>_analysis.json`; if it doesn't exist, `GraphAnalysis.blank()` and the human fills in everything in the GUI), then launches `gui.app.TracingApp`.

**`src/extractor/mcp_server.py`** — MCP entry point (`trace_chart` tool). Checks the call before launching (image opens, `GraphAnalysis.agent_problems()` against the image size, resumed file valid) and raises an error listing every problem; returns the GUI's stderr if it exits within 5 s. Writes the agent's `GraphAnalysis` to `<image_stem>_analysis.json` (unless it already exists, which resumes the human's work) and launches the CLI with it as a subprocess (the GUI needs its own console/desktop access, notably on Windows).

**`src/extractor/gui/`** — The interactive Qt window. Human accepts or corrects the agent-placed calibration ticks and waypoints. Every edit, and each finished line's simplified trace (`LineInfo.trace`/`trace_pixels`, hidden from the agent's schema), is saved back into the analysis JSON — one file per image, and re-opening it resumes the work. `TickLabel.origin`/`LineInfo.origin` (also hidden) mark what the human placed or finished; on re-open only `"agent"` items ask for approval. A tick's `value` may be null (blank start) until the human types it; lines can be added with the step list's **+ Add line** row and deleted with a line row's **✕**. CSV is an optional export of it. The `PathfindingCache` is built lazily on first trace (after the second waypoint click) so the window appears immediately on startup.
- `app.py` — `TracingApp`: the calibrate → trace → save wizard (state machine, panel UI, step list, saving traces to the JSON, CSV export).
- `image_view.py` — `ImageView`: the chart view + loupe magnifier, self-contained.
- `calibration.py` — `axis_value()`/`to_data()`: the pixel↔data coordinate transform (linear/log), pure and unit-tested.

**`src/extractor/processing/`** — Shared computation, no UI.
- `tracer.py` — `build_cache()` + `trace()`: the entry point into pathfinding.
- `pathfinding.py` — `TracerParams`, `PathfindingCache`, `trace_lines()`: two-pass Dijkstra + optional simplification
- `ridge.py` — `multiscale_hessian_ridge(sigmas, bright_ridges)`: ridge strength map. `sigmas` controls which line thicknesses are detected; `bright_ridges` flips the polarity.
- `embeddings.py` — `EmbeddingState` and `ResNetEmbedder` (ResNet-50 layer 2/3/4 patch embeddings)

---

## Intended use case

**Agent → Human handoff workflow:** an agent (vision-capable) inspects the chart image, chooses `TracerParams`, calibration ticks and line labels, places tick and waypoint pixels, then launches `graph-tracer` (CLI) or calls `trace_chart` (MCP). Either way, a human then takes over in the GUI: accepts or corrects the four calibration ticks and each line's waypoints; the traces land in the analysis JSON.

This is the primary design driver for `schema.py`/`cli.py`/`mcp_server.py`: get an agent's parameters into a `GraphAnalysis` with minimal human input. Optimize for **agent→human handoff**, not backwards compatibility or manual CLI usage.

Parameter-selection guidance for agents (what `w_ridge`, `w_color`, waypoints etc. should be set to for a given chart) lives in `schema.py`'s `AGENT_GUIDE` and the schema field descriptions, not in this file — an agent driving the installed CLI or MCP server won't have this file in context. The CLI's `--help` and the `trace_chart` tool description both show `AGENT_GUIDE`; keep it in sync with `GraphAnalysis`/`TracerParams` when they change.
