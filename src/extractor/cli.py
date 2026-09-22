"""CLI entry point for the graph tracer.

Usage:
    uv run graph-tracer \\
        --image example_graph.png \\
        --x-ticks "0:0" "24:24" \\
        --y-ticks "100:100" "1000:1000" \\
        --x-scale linear --y-scale log \\
        --x-label "Months since launch" --y-label "Value" --title "Startup Growth Metrics" \\
        --lines "Revenue:red solid:w_ridge=5:w_color=8" \\
                "Defect rate:blue solid:w_ridge=5:w_color=8" \\
                "Active users:blue dashed:w_ridge=5:w_color=1:w_emb=9"

"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from PyQt6.QtWidgets import QApplication

from extractor.gui.app import TracingApp
from extractor.processing.pathfinding import TracerParams
from extractor.schema import GraphAnalysis, LineInfo, TickLabel


def _parse_tick(s: str) -> TickLabel:
    """Parse "label:value" → TickLabel.  The colon before the value is the last one."""
    label, value = s.rsplit(":", 1)
    return TickLabel(label=label.strip(), value=float(value))


def _parse_line(s: str) -> LineInfo:
    """Parse "label:color:key=value:key=value..." → LineInfo.

    Format: label:color_hint[:param=value]*
    Examples:
      "GDP:blue"
      "GDP:blue:w_ridge=8:w_color=5"
      "Inflation:red:w_ridge=3"

    color_hint also drives the GUI's line color: any CSS/SVG color keyword
    (e.g. "steelblue", "darkorange") is used directly, otherwise a fallback
    palette color is assigned by line order. Pick the closest matching
    keyword as a best guess; don't reuse one across lines that share a hue
    family, or they'll get the same swatch.
    """
    parts = s.split(":")
    if len(parts) < 2:
        raise ValueError(f"Line format must be 'label:color[:param=value...]', got '{s}'")

    label = parts[0].strip()
    color_hint = parts[1].strip()

    kwargs = {"label": label, "color_hint": color_hint}
    for param_str in parts[2:]:
        if "=" not in param_str:
            raise ValueError(f"Param must be 'key=value', got '{param_str}' in '{s}'")
        key, value = param_str.split("=", 1)
        key = key.strip()
        value = value.strip()

        if key in ("w_ridge", "w_color", "w_emb"):
            try:
                kwargs[key] = float(value)
            except ValueError as e:
                raise ValueError(f"Param {key}={value}: expected a number") from e
        else:
            raise ValueError(f"Unknown per-line param '{key}'. Allowed: w_ridge, w_color, w_emb")

    return LineInfo(**kwargs)


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="graph-tracer",
        description=(
            "Interactive graph line tracer. Calibrate axes by clicking tick marks, "
            "trace data lines by clicking waypoints, then save as CSV."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required
    p.add_argument("--image", required=True, metavar="PATH",
                   help="Path to the graph image file.")
    p.add_argument("--x-ticks", nargs=2, required=True, metavar="LABEL:VALUE",
                   help='Two X-axis calibration ticks, e.g. "1990:1990.0" "2020:2020.0".')
    p.add_argument("--y-ticks", nargs=2, required=True, metavar="LABEL:VALUE",
                   help='Two Y-axis calibration ticks, e.g. "0:0" "100:100".')
    p.add_argument("--x-scale", choices=["linear", "log"], default="linear",
                   help="X-axis scale (default: linear).")
    p.add_argument("--y-scale", choices=["linear", "log"], default="linear",
                   help="Y-axis scale (default: linear).")
    p.add_argument("--lines", nargs="+", required=True, metavar="LABEL:COLOR",
                   help='Data series to trace, e.g. "GDP Growth:blue solid". '
                        "Any CSS/SVG color keyword (e.g. steelblue, darkorange) "
                        "sets that line's GUI swatch/trace color — pick your closest "
                        "guess, and use different keywords for lines in the same hue "
                        "family so each gets a distinct swatch; otherwise a fallback "
                        "palette is used.")
    p.add_argument("--title", default="", metavar="TEXT",
                   help="Chart title (written to CSV metadata).")
    p.add_argument("--x-label", default="", metavar="TEXT",
                   help="X-axis label (written to CSV metadata).")
    p.add_argument("--y-label", default="", metavar="TEXT",
                   help="Y-axis label (written to CSV metadata).")

    # Output
    p.add_argument("--output", metavar="PATH",
                   help="Output CSV path (default: <image_stem>_traces.csv).")

    # --- TracerParams ---
    tp = p.add_argument_group("tracing parameters")
    tp.add_argument("--sigmas", nargs="+", type=float, default=None,
                    metavar="S", help="Ridge detection scales in px (default: 1 2 4 8). "
                    "Use thinner scales like '1 2 4' for thin/sharp lines, "
                    "thicker like '2 4 8' for thick or blurry lines.")
    tp.add_argument("--bright-ridges", action="store_true", default=None,
                    help="Set if data lines are bright on a dark background.")
    tp.add_argument("--w-ridge", type=float, default=None,
                    metavar="W", help="Ridge cost weight 0-20 (default: 3). "
                    "Raise to 8-15 for crisp high-contrast lines, "
                    "lower to 1-3 for faint or noisy lines.")
    tp.add_argument("--w-color", type=float, default=None,
                    metavar="W", help="Color cost weight 0-20 (default: 3). "
                    "Raise to 6-12 for distinct saturated colors, "
                    "lower to 0-2 for black or grayscale lines.")
    tp.add_argument("--w-emb", type=float, default=None,
                    metavar="W", help="Embedding cost weight 0-20 (default: 0). "
                    "Only raise to 5-10 when two or more lines share a color and "
                    "differ only in style (solid/dashed/dotted); costs an extra "
                    "ResNet pass, so leave at 0 otherwise.")
    tp.add_argument("--color-sigma", type=float, default=None,
                    metavar="S", help="Color similarity bandwidth, must be > 0 "
                    "(default: 0.3). Use 0.1-0.2 for vivid saturated colors, "
                    "0.3-0.5 for muted/pastel, 0.5+ for near-grayscale.")
    tp.add_argument("--resnet-layer", type=int, choices=[2, 3, 4], default=None,
                    help="ResNet-50 layer to embed from (default: 3).")
    tp.add_argument("--device", default=None,
                    help="Torch device, e.g. cuda (default: cpu).")
    tp.add_argument("--band-width", type=int, default=None,
                    metavar="N", help="Corridor margin in patches (default: 2).")
    tp.add_argument("--use-rdp", action=argparse.BooleanOptionalAction, default=None,
                    help="Enable/disable RDP path simplification (default: on).")
    tp.add_argument("--rdp-epsilon", type=float, default=None,
                    metavar="E", help="RDP tolerance in pixels (default: 2.5).")
    tp.add_argument("--use-visvalingam", action=argparse.BooleanOptionalAction, default=None,
                    help="Enable/disable Visvalingam-Whyatt simplification (default: on).")
    tp.add_argument("--visvalingam-min-area", type=float, default=None,
                    metavar="A", help="Visvalingam min triangle area px² (default: 100).")

    return p


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()

    # Build TracerParams — only override fields that were explicitly supplied
    overrides: dict = {}
    if args.sigmas is not None:
        overrides["sigmas"] = args.sigmas
    if args.bright_ridges:
        overrides["bright_ridges"] = True
    for attr in ("w_ridge", "w_color", "w_emb", "color_sigma",
                 "band_width", "rdp_epsilon", "visvalingam_min_area"):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[attr] = val
    for attr in ("resnet_layer", "device"):
        val = getattr(args, attr, None)
        if val is not None:
            overrides[attr] = val
    if args.use_rdp is not None:
        overrides["use_rdp"] = args.use_rdp
    if args.use_visvalingam is not None:
        overrides["use_visvalingam"] = args.use_visvalingam

    params = TracerParams(**overrides)

    image_path = Path(args.image)
    output_path = args.output or str(image_path.with_name(image_path.stem + "_traces.csv"))

    analysis = GraphAnalysis(
        x_ticks=[_parse_tick(t) for t in args.x_ticks],
        y_ticks=[_parse_tick(t) for t in args.y_ticks],
        x_scale=args.x_scale,
        y_scale=args.y_scale,
        lines=[_parse_line(line) for line in args.lines],
        params=params,
        title=args.title,
        x_label=args.x_label,
        y_label=args.y_label,
    )

    image_rgb = np.array(Image.open(image_path).convert("RGB"))

    app = QApplication(sys.argv)
    app.setStyle("Fusion")

    window = TracingApp(image_rgb, analysis, output_path, cache=None, image_path=str(image_path))
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
