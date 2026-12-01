"""CLI entry point for the graph tracer.

Usage:
    uv run graph-tracer --image example_graph.png --analysis example_graph_analysis.json
    uv run graph-tracer --image example_graph.png   # no agent: the human fills in everything
    uv run graph-tracer --schema

The analysis JSON is a GraphAnalysis (see --help for how to fill it in). The
GUI saves the human's edits and each finished line's trace back into it, so it
is the one file holding everything about the image, and re-running the same
command resumes the work. Without one, the GUI starts blank and creates it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from pydantic import ValidationError
from PyQt6.QtWidgets import QApplication

from extractor.gui.app import TracingApp
from extractor.schema import AGENT_GUIDE, GraphAnalysis


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="graph-tracer",
        description=(
            "Interactive graph line tracer. Loads an agent-written analysis JSON, "
            "lets a human accept or correct the calibration ticks and line "
            "waypoints. The human's edits and the traced lines are saved back into "
            "the analysis JSON, so re-running resumes the work; CSV export is optional."
        ),
        epilog=AGENT_GUIDE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--image", metavar="PATH", help="Path to the graph image file.")
    p.add_argument("--analysis", metavar="PATH",
                   help="GraphAnalysis JSON file (see --schema), default "
                        "<image_stem>_analysis.json. Overwritten with the human's "
                        "edits and traces; if it doesn't exist, the human fills "
                        "in everything in the GUI and it is created.")
    p.add_argument("--output", metavar="PATH",
                   help="Path for the optional CSV export (default: <image_stem>_traces.csv).")
    p.add_argument("--schema", action="store_true",
                   help="Print the GraphAnalysis JSON schema and exit.")
    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.schema:
        print(json.dumps(GraphAnalysis.model_json_schema(), indent=2))
        return
    if not args.image:
        parser.error("--image is required")

    image_path = Path(args.image)
    analysis_path = Path(args.analysis or image_path.with_name(image_path.stem + "_analysis.json"))
    output_path = args.output or str(image_path.with_name(image_path.stem + "_traces.csv"))

    if analysis_path.exists():
        try:
            analysis = GraphAnalysis.model_validate_json(analysis_path.read_text(encoding="utf-8"))
        except ValidationError as e:
            parser.error(f"invalid analysis in {analysis_path}:\n{e}")
    else:
        analysis = GraphAnalysis.blank()

    image_rgb = np.array(Image.open(image_path).convert("RGB"))

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = TracingApp(
        image_rgb, analysis, output_path,
        image_path=str(image_path), analysis_path=analysis_path,
    )
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
