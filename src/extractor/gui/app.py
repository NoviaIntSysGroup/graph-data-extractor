"""Interactive graph-tracing Qt window.

Receives a pre-parsed GraphAnalysis (axis ticks, line labels, tracing params)
and guides the user through calibration and line tracing. Every edit, including
each finished line's trace, is saved back into the analysis JSON; CSV is an
optional export of it.

Can be driven by the CLI (`cli.py`) or any other caller.
"""
from __future__ import annotations

import csv
import datetime
import re
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainterPath,
    QPen,
    QPixmap,
    QTransform,
)
from PyQt6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGraphicsItem,
    QGraphicsScene,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from extractor.gui.calibration import to_data
from extractor.gui.image_view import ACCENT_COLOR, TRACE_WIDTH, ImageView, cased_pens, contrast_outline
from extractor.processing.pathfinding import PathfindingCache, TracerParams, snap_to_color
from extractor.processing.tracer import build_cache, trace
from extractor.schema import GraphAnalysis, LineInfo

_CALIB_X0, _CALIB_X1 = "calib_x0", "calib_x1"
_CALIB_Y0, _CALIB_Y1 = "calib_y0", "calib_y1"
_TRACING, _DONE = "tracing", "done"
_CALIB_STEPS = (_CALIB_X0, _CALIB_X1, _CALIB_Y0, _CALIB_Y1)
_ADD_LINE = "add_line"  # the step list's "+ Add line" row

# Step-list row status -> (glyph, color). Kept together since every row picks
# exactly one of these to render its status column.
_STEP_STATUS_STYLE = {
    "current": ("▶", "#2f6feb"),   # ▶ blue
    "done": ("✓", "#2f9e44"),      # ✓ green
    "pending": ("○", "#c7cbd3"),   # ○ light gray
}

# Fallback palette for a line's swatch/trace color, used when its color_hint
# doesn't name a recognized CSS/SVG color (see _parse_hint_color below).
_LINE_COLORS = [
    QColor(255, 80, 80), QColor(80, 160, 255), QColor(80, 220, 80),
    QColor(255, 180, 0), QColor(200, 80, 255), QColor(0, 210, 180),
    QColor(255, 130, 0),
]


def _parse_hint_color(color_hint: str) -> QColor | None:
    """First CSS/SVG color keyword (e.g. "cornflowerblue") in `color_hint`, or None."""
    for word in re.findall(r"[a-z]+", color_hint.lower()):
        color = QColor(word)
        if color.isValid():
            return color
    return None


def _fmt_num(v: float | None) -> str:
    return "?" if v is None else f"{v:g}"


# Tick-value spinbox value meaning "not entered yet" (shown as "?").
_NO_VALUE = -1e9


class _PlainNumberSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that displays trimmed numbers ("1990" rather than
    "1990.0000") instead of a fixed decimal count, matching `_fmt_num`
    formatting used for every other number shown in the panel."""

    def textFromValue(self, value: float) -> str:
        return _fmt_num(value)

    def valueFromText(self, text: str) -> float:
        try:
            return float(text.replace(",", "."))
        except ValueError:
            return self.value()


_STYLESHEET = """
QWidget {
    background-color: #f4f5f7;
    color: #1f2430;
    font-size: 10.5pt;
}
QMainWindow, QGraphicsView {
    background-color: #e7e9ed;
}
QPushButton {
    background-color: #ffffff;
    border: 1px solid #d0d4da;
    border-radius: 6px;
    padding: 6px 10px;
}
QPushButton:hover:enabled {
    background-color: #eef1f5;
}
QPushButton:pressed:enabled {
    background-color: #e2e6eb;
}
QPushButton:disabled {
    color: #a5abb5;
    background-color: #f4f5f7;
}
QPushButton#saveButton {
    background-color: #2f6feb;
    color: white;
    border: none;
    border-radius: 8px;
}
QPushButton#saveButton:hover:enabled {
    background-color: #2a5fcf;
}
QPushButton#saveButton:disabled {
    background-color: #b7c6ee;
    color: #eef1f8;
}
QFrame#separator {
    color: #d0d4da;
}
QLabel#instructionLabel {
    background-color: #ffffff;
    border: 1px solid #d0d4da;
    border-radius: 6px;
    padding: 8px;
}
QListWidget#stepList {
    border: none;
}
QListWidget#stepList::item {
    border: none;
}
QListWidget#stepList::item:selected {
    background: transparent;
}
"""


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------

class TracingApp(QMainWindow):
    def __init__(
        self,
        image_rgb: np.ndarray,
        analysis: GraphAnalysis,
        output_path: str,
        cache: PathfindingCache | None = None,
        image_path: str | None = None,
        analysis_path: Path | None = None,
    ) -> None:
        super().__init__()
        self.image_rgb = image_rgb
        self.analysis = analysis
        self.output_path = output_path
        self._image_path = image_path
        self._analysis_path = analysis_path
        self._h, self._w = image_rgb.shape[:2]
        self._cache: PathfindingCache | None = cache

        self._x_calib: list[tuple[int, float] | None] = [None, None]
        self._y_calib: list[tuple[int, float] | None] = [None, None]
        self._phase = _CALIB_X0
        self._line_idx = 0
        self._waypoints: list[tuple[int, int]] = []
        self._segments: list[np.ndarray] = []
        self._traced: dict[str, np.ndarray] = {}
        self._traced_segs: dict[str, list[np.ndarray]] = {}
        self._waypoint_items: list = []
        self._segment_items: list = []
        self._live_params: TracerParams = analysis.params
        self._last_cost: np.ndarray | None = None
        self._show_heatmap = False
        self._simplify_disabled = False
        self._linear_only = False

        # Step-navigation state: lets the human jump back to any calibration
        # tick or any line (finished or not) via the step list, without losing
        # work already done elsewhere.
        self._line_waypoints: dict[int, list[tuple[int, int]]] = {}
        for idx, line in enumerate(analysis.lines):
            if not line.waypoints:
                continue
            points = [self._to_pixel(x, y)[::-1] for x, y in line.waypoints]
            if line.origin == "agent" and line.color:  # estimates; a human's clicks stay put
                points = snap_to_color(image_rgb, points, line.color, analysis.params)
            self._line_waypoints[idx] = points
        self._finished_items: dict[int, list] = {}
        self._calib_positions: dict[str, tuple[int, int]] = {}
        self._calib_cross_items: dict[str, list] = {}
        # Agent-suggested (col, row) per calibration tick, awaiting human accept.
        self._calib_proposals: dict[str, tuple[int, int]] = {}

        self._setup_ui()
        self._restore_human_work()
        self._seed_live_params()
        self._update_panel()
        if self._phase == _TRACING:
            # Deferred so the window shows before the first trace builds the cache.
            QTimer.singleShot(0, lambda: (self._enter_line(self._line_idx), self._update_panel()))

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        title = f"Graph Tracer — {self.analysis.title}" if self.analysis.title else "Graph Tracer"
        self.setWindowTitle(title)
        self.resize(1300, 860)
        self.setStyleSheet(_STYLESHEET)
        # Force the status bar into existence now, before the view is first fit —
        # QMainWindow otherwise creates it lazily on the first showMessage() call
        # (during the first retrace), shrinking the view and visibly re-fitting it.
        self.statusBar()
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(4, 4, 4, 4)
        root.setSpacing(8)

        self._scene = QGraphicsScene()
        pixmap = _to_pixmap(self.image_rgb)
        self._base_pixmap = pixmap
        self._pixmap_item = self._scene.addPixmap(pixmap)
        self._view = ImageView(self._scene, self._on_click, pixmap, self._get_loupe_segments)
        self._view.set_fit_item(self._pixmap_item)
        self._view.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        root.addWidget(self._view, stretch=4)

        panel = QWidget()
        panel.setFixedWidth(290)
        outer = QVBoxLayout(panel)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(8)

        outer.addWidget(self._build_step_list())
        outer.addWidget(self._build_separator())
        outer.addWidget(self._build_instruction_panel())
        outer.addWidget(self._build_middle_section(), stretch=1)
        outer.addWidget(self._build_bottom_section())

        root.addWidget(panel)

    def _build_separator(self) -> QFrame:
        sep = QFrame()
        sep.setObjectName("separator")
        sep.setFrameShape(QFrame.Shape.HLine)
        sep.setFrameShadow(QFrame.Shadow.Sunken)
        return sep

    def _build_instruction_panel(self) -> QWidget:
        """Reserved space below the step list for the current step's
        instructions. Kept out of the list itself so rows stay a uniform,
        scannable single line and moving between steps doesn't reflow it."""
        self._instruction_label = QLabel()
        self._instruction_label.setWordWrap(True)
        self._instruction_label.setObjectName("instructionLabel")
        return self._instruction_label

    def _build_step_list(self) -> QWidget:
        """Always-visible list of every step, grouped under "Calibration" and
        "Tracing" section headers (4 calibration ticks, then every line).

        Each row is a custom widget (icon + color swatch + label); the current
        row is highlighted but stays single-line — its instructions go in the
        reserved panel below (`_build_instruction_panel`), not in the row.
        Clicking a row jumps to that step via `_jump_to_step`; header rows are
        not clickable. Rows are rebuilt by `_refresh_step_list` whenever
        `_phase`/`_line_idx` changes.
        """
        self._step_list = QListWidget()
        self._step_list.setObjectName("stepList")
        self._step_list.setMaximumHeight(260)
        self._step_list.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._step_list.itemClicked.connect(self._on_step_clicked)
        return self._step_list

    def _build_middle_section(self) -> QWidget:
        """Scrollable, phase-dependent controls — which group is visible is
        driven entirely by `_update_panel`'s visibility calls, not by rebuilding."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        # The panel has a fixed width by design — only ever scroll vertically.
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget()
        mv = QVBoxLayout(content)
        mv.setContentsMargins(0, 0, 0, 0)
        mv.setSpacing(10)

        self._calib_params_group = self._build_calib_params_group()
        self._line_weights_group = self._build_line_weights_group()
        self._global_toggles_group = self._build_global_toggles_group()

        mv.addWidget(self._calib_params_group)
        mv.addWidget(self._line_weights_group)
        mv.addWidget(self._build_separator())
        mv.addWidget(self._global_toggles_group)
        mv.addStretch()

        scroll.setWidget(content)
        return scroll

    def _build_calib_value_edit(self) -> QDoubleSpinBox:
        spin = _PlainNumberSpinBox()
        spin.setRange(_NO_VALUE, 1e9)
        spin.setSpecialValueText("?")
        spin.setDecimals(4)
        spin.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spin.setKeyboardTracking(False)  # only fires on Enter/focus-out, not per keystroke
        spin.setMaximumWidth(90)  # two columns must fit the panel's fixed width
        return spin

    def _build_calib_params_group(self) -> QWidget:
        """All four tick values plus the axis-scale and axis-label captions,
        always visible together during calibration so a correction doesn't
        require stepping through each tick one at a time."""
        group = QWidget()
        gv = QVBoxLayout(group)
        gv.setContentsMargins(0, 0, 0, 0)
        gv.setSpacing(8)

        columns = QHBoxLayout()
        columns.setSpacing(16)

        x_form = QFormLayout()
        x_form.setSpacing(4)
        self._x1_edit = self._build_calib_value_edit()
        self._x2_edit = self._build_calib_value_edit()
        x_form.addRow("X1", self._x1_edit)
        x_form.addRow("X2", self._x2_edit)
        columns.addLayout(x_form)

        y_form = QFormLayout()
        y_form.setSpacing(4)
        self._y1_edit = self._build_calib_value_edit()
        self._y2_edit = self._build_calib_value_edit()
        y_form.addRow("Y1", self._y1_edit)
        y_form.addRow("Y2", self._y2_edit)
        columns.addLayout(y_form)

        gv.addLayout(columns)

        scales_form = QFormLayout()
        scales_form.setSpacing(4)
        self._x_scale_combo = QComboBox()
        self._x_scale_combo.addItems(["linear", "log"])
        self._y_scale_combo = QComboBox()
        self._y_scale_combo.addItems(["linear", "log"])
        scales_form.addRow("X scale", self._x_scale_combo)
        scales_form.addRow("Y scale", self._y_scale_combo)
        gv.addLayout(scales_form)

        labels_form = QFormLayout()
        labels_form.setSpacing(4)
        self._xlabel_edit = QLineEdit()
        self._ylabel_edit = QLineEdit()
        labels_form.addRow("X label", self._xlabel_edit)
        labels_form.addRow("Y label", self._ylabel_edit)
        gv.addLayout(labels_form)

        self._x1_edit.valueChanged.connect(lambda v: self._on_calib_value_edited(_CALIB_X0, v))
        self._x2_edit.valueChanged.connect(lambda v: self._on_calib_value_edited(_CALIB_X1, v))
        self._y1_edit.valueChanged.connect(lambda v: self._on_calib_value_edited(_CALIB_Y0, v))
        self._y2_edit.valueChanged.connect(lambda v: self._on_calib_value_edited(_CALIB_Y1, v))
        self._x_scale_combo.currentTextChanged.connect(self._on_x_scale_edited)
        self._y_scale_combo.currentTextChanged.connect(self._on_y_scale_edited)
        self._xlabel_edit.textChanged.connect(self._on_x_label_edited)
        self._ylabel_edit.textChanged.connect(self._on_y_label_edited)

        return group

    def _build_param_spin(
        self, minimum: float, maximum: float, step: float, decimals: int, handler
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.valueChanged.connect(handler)
        return spin

    def _build_line_weights_group(self) -> QWidget:
        """Per-line tracing weights and overrides — reseeded to defaults on
        every `_enter_line` (see `_seed_live_params`), unlike the global
        toggles below."""
        group = QWidget()
        gv = QVBoxLayout(group)
        gv.setContentsMargins(0, 0, 0, 0)
        gv.setSpacing(8)

        gv.addWidget(self._build_step_group_header("This line"))

        params_form = QFormLayout()
        params_form.setSpacing(4)
        self._w_ridge_spin = self._build_param_spin(0.0, 20.0, 0.5, 1, lambda v: self._on_weight_changed("w_ridge", v))
        params_form.addRow("Ridge weight", self._w_ridge_spin)
        self._w_color_spin = self._build_param_spin(0.0, 20.0, 0.5, 1, lambda v: self._on_weight_changed("w_color", v))
        params_form.addRow("Color weight", self._w_color_spin)
        self._w_emb_spin = self._build_param_spin(0.0, 20.0, 0.5, 1, lambda v: self._on_weight_changed("w_emb", v))
        params_form.addRow("Embedding weight", self._w_emb_spin)
        gv.addLayout(params_form)

        self._heatmap_check = QCheckBox("Show Cost Heatmap  [H]")
        self._heatmap_check.toggled.connect(self._on_heatmap_toggled)
        gv.addWidget(self._heatmap_check)

        self._simplify_check = QCheckBox("Disable Simplification  [D]")
        self._simplify_check.toggled.connect(self._on_simplify_toggled)
        gv.addWidget(self._simplify_check)

        self._linear_check = QCheckBox("Linear Interpolation Only  [L]")
        self._linear_check.toggled.connect(self._on_linear_toggled)
        gv.addWidget(self._linear_check)

        return group

    def _build_global_toggles_group(self) -> QWidget:
        """Controls that apply to every line, not just the current one —
        kept separate from the per-line weights above so it's clear these
        don't get reseeded when switching lines (see `_seed_live_params`)."""
        group = QWidget()
        gv = QVBoxLayout(group)
        gv.setContentsMargins(0, 0, 0, 0)
        gv.setSpacing(8)

        gv.addWidget(self._build_step_group_header("All lines"))

        self._bright_ridges_check = QCheckBox("Bright background")
        self._bright_ridges_check.toggled.connect(self._on_bright_ridges_toggled)
        gv.addWidget(self._bright_ridges_check)

        return group

    def _build_bottom_section(self) -> QWidget:
        bottom = QWidget()
        bv = QVBoxLayout(bottom)
        bv.setContentsMargins(0, 0, 0, 0)
        bv.setSpacing(6)

        self._accept_btn = QPushButton()
        self._undo_btn = QPushButton("Undo Waypoint  [Z]")
        self._save_btn = QPushButton("💾  Export CSV")
        self._save_btn.setObjectName("saveButton")

        for btn in (self._accept_btn, self._undo_btn):
            btn.setFixedHeight(34)
        self._save_btn.setFixedHeight(42)
        sf = QFont()
        sf.setPointSize(11)
        sf.setBold(True)
        self._save_btn.setFont(sf)

        self._accept_btn.clicked.connect(self._on_accept)
        self._undo_btn.clicked.connect(self._on_undo)
        self._save_btn.clicked.connect(self._on_save)

        for btn in (self._accept_btn, self._undo_btn, self._save_btn):
            bv.addWidget(btn)
        return bottom

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self._on_accept()
        elif key == Qt.Key.Key_Z:
            self._on_undo()
        elif key == Qt.Key.Key_H:
            self._heatmap_check.setChecked(not self._heatmap_check.isChecked())
        elif key == Qt.Key.Key_D:
            self._simplify_check.setChecked(not self._simplify_check.isChecked())
        elif key == Qt.Key.Key_L:
            self._linear_check.setChecked(not self._linear_check.isChecked())
        else:
            super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Click handler
    # ------------------------------------------------------------------

    def _to_pixel(self, x: float, y: float) -> tuple[int, int]:
        """(col, row) of image coordinate (x, y), clamped inside the image."""
        return int(max(0, min(round(x), self._w - 1))), int(max(0, min(round(y), self._h - 1)))

    def _on_click(self, scene_x: float, scene_y: float) -> None:
        col, row = self._to_pixel(scene_x, scene_y)

        if self._phase in _CALIB_STEPS:
            self._complete_calib_step(self._phase, col, row)
        elif self._phase == _TRACING:
            self._unfinish_current_line_if_needed()
            self.analysis.lines[self._line_idx].origin = "human"
            self._waypoints.append((row, col))
            self._add_dot(col, row)
            self._line_waypoints[self._line_idx] = list(self._waypoints)
            if len(self._waypoints) >= 2:
                self._retrace_all_segments()

        self._update_panel()

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_accept(self) -> None:
        """Accept the current step: the suggested calibration tick, or the traced line."""
        if self._phase == _TRACING:
            self._on_finish()
            return
        proposal = self._calib_proposals.get(self._phase)
        if proposal is None:
            return
        self._complete_calib_step(self._phase, *proposal)
        self._update_panel()

    def _on_add_line(self) -> None:
        """Ask for a series name, append a human-made line, and trace it now if calibrated."""
        labels = {li.label for li in self.analysis.lines}
        default = next(f"Line {n}" for n in range(1, len(labels) + 2) if f"Line {n}" not in labels)
        name, ok = QInputDialog.getText(self, "Add Line", "Series name:", text=default)
        name = name.strip()
        if not ok or not name:
            return
        if name in labels:
            QMessageBox.warning(self, "Name taken", f'A line named "{name}" already exists.')
            return
        self.analysis.lines.append(LineInfo(label=name, color_hint="", origin="human"))
        if self._calibration_complete():
            self._enter_line(len(self.analysis.lines) - 1)
        self._update_panel()

    def _delete_line(self, idx: int) -> None:
        """Remove line `idx` with its waypoints and trace, once the human confirms."""
        label = self.analysis.lines[idx].label
        answer = QMessageBox.question(self, "Delete line", f'Delete line "{label}" and its trace?')
        if answer != QMessageBox.StandardButton.Yes:
            return
        if self._phase == _TRACING:
            self._clear_line_graphics()
        for items in self._finished_items.values():
            for item in items:
                self._scene.removeItem(item)
        self._traced.pop(label, None)
        self._traced_segs.pop(label, None)
        del self.analysis.lines[idx]
        self._line_waypoints = {
            (i - 1 if i > idx else i): w for i, w in self._line_waypoints.items() if i != idx
        }
        # Redraw the finished traces: their fallback palette colors follow line order.
        self._finished_items = {}
        for i, line in enumerate(self.analysis.lines):
            for seg in self._traced_segs.get(line.label, []):
                self._finished_items.setdefault(i, []).extend(self._draw_segment(seg, self._line_color(i)))

        if self._line_idx > idx:
            self._line_idx -= 1
        if self._phase == _TRACING and self._line_idx < len(self.analysis.lines):
            self._enter_line(self._line_idx)
        elif self._phase == _TRACING:  # deleted the last line while on it
            self._phase = _DONE
            self._waypoints = []
            self._last_cost = None
            self._refresh_pixmap()
        self._update_panel()

    def _on_finish(self) -> None:
        if self._phase != _TRACING or not self._waypoints:
            return
        self.analysis.lines[self._line_idx].origin = "human"
        if self._segments:
            label = self.analysis.lines[self._line_idx].label
            self._traced[label] = np.vstack(self._segments)
            self._traced_segs[label] = list(self._segments)
            self._finished_items[self._line_idx] = self._segment_items
            self._segment_items = []
        self._clear_waypoint_markers()
        self._advance()
        self._view.refresh_loupe()

    def _on_undo(self) -> None:
        if self._phase != _TRACING or not self._waypoints:
            return
        self._unfinish_current_line_if_needed()
        self.analysis.lines[self._line_idx].origin = "human"
        self._waypoints.pop()
        self._line_waypoints[self._line_idx] = list(self._waypoints)
        if self._waypoint_items:
            self._scene.removeItem(self._waypoint_items.pop())
        self._clear_segment_graphics()
        if len(self._waypoints) >= 2:
            self._retrace_all_segments()
        else:
            self._last_cost = None
            self._refresh_pixmap()
        self._update_panel()
        self._view.refresh_loupe()

    def _on_save(self) -> None:
        if not self._traced:
            QMessageBox.warning(self, "Nothing to save", "No lines have been traced yet.")
            return
        if not self._calibration_complete():
            QMessageBox.warning(
                self, "Calibration incomplete",
                "Finish calibrating all four axis ticks before exporting.",
            )
            return
        store_traces(self.analysis, self._traced)
        write_csv(Path(self.output_path), self.analysis, self._image_path)
        QMessageBox.information(self, "Exported", f"Traces written to:\n{self.output_path}")
        self.close()

    # ------------------------------------------------------------------
    # Tracing
    # ------------------------------------------------------------------

    def _apply_line_overrides(self, params, line_info):
        """Apply per-line param overrides to create a modified TracerParams."""
        overrides = {}
        if line_info.w_ridge is not None:
            overrides["w_ridge"] = line_info.w_ridge
        if line_info.w_color is not None:
            overrides["w_color"] = line_info.w_color
        if line_info.w_emb is not None:
            overrides["w_emb"] = line_info.w_emb

        if not overrides:
            return params

        return params.model_copy(update=overrides)

    def _cache_params(self) -> TracerParams:
        """Global params with w_emb raised to the max any line requests.

        The embedding pass runs once per image and is shared by every line, so it
        must be enabled if ANY line needs it, even when the global default is 0.
        """
        line_w_embs = [li.w_emb for li in self.analysis.lines if li.w_emb is not None]
        w_emb = max(self.analysis.params.w_emb, *line_w_embs) if line_w_embs else self.analysis.params.w_emb
        return self.analysis.params.model_copy(update={"w_emb": w_emb})

    def _seed_live_params(self) -> None:
        """Reset the human-editable params to this line's agent-set defaults."""
        if self._line_idx < len(self.analysis.lines):
            line_info = self.analysis.lines[self._line_idx]
            self._live_params = self._apply_line_overrides(self.analysis.params, line_info)
        else:
            self._live_params = self.analysis.params
        for spin, value in (
            (self._w_ridge_spin, self._live_params.w_ridge),
            (self._w_color_spin, self._live_params.w_color),
            (self._w_emb_spin, self._live_params.w_emb),
        ):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self._bright_ridges_check.blockSignals(True)
        self._bright_ridges_check.setChecked(not self._live_params.bright_ridges)
        self._bright_ridges_check.blockSignals(False)
        self._show_heatmap = False
        self._heatmap_check.blockSignals(True)
        self._heatmap_check.setChecked(False)
        self._heatmap_check.blockSignals(False)
        self._simplify_disabled = False
        self._simplify_check.blockSignals(True)
        self._simplify_check.setChecked(False)
        self._simplify_check.blockSignals(False)
        self._linear_only = False
        self._linear_check.blockSignals(True)
        self._linear_check.setChecked(False)
        self._linear_check.blockSignals(False)

    def _calibration_complete(self) -> bool:
        return all(p is not None for p in self._x_calib + self._y_calib)

    def _next_calib_phase(self) -> str:
        """First not-yet-done calibration step, else back to tracing/done."""
        for step in _CALIB_STEPS:
            if not self._step_done(step):
                return step
        return _TRACING if self._line_idx < len(self.analysis.lines) else _DONE

    def _complete_calib_step(self, step: str, col: int, row: int) -> None:
        """Set `step`'s tick at (col, row) and move on to the first step still needing
        the human (the same one while its value is missing), entering a line once calibrated."""
        self._set_calib_point(step, col, row)
        self._phase = self._next_calib_phase()
        if self._phase == _TRACING:
            self._enter_line(self._line_idx)

    def _set_calib_point(self, step: str, col: int, row: int) -> None:
        """Place `step`'s tick at (col, row); it calibrates its axis once it also has a value."""
        self._calib_positions[step] = (col, row)
        self._calib_proposals.pop(step, None)
        i = _CALIB_STEPS.index(step)
        tick = (*self.analysis.x_ticks, *self.analysis.y_ticks)[i]
        tick.pixel, tick.origin = (col, row), "human"
        is_x = i < 2
        calib = self._x_calib if is_x else self._y_calib
        calib[i % 2] = None if tick.value is None else (col if is_x else row, tick.value)
        self._set_calib_cross(step, col, row, f"{'x' if is_x else 'y'}={_fmt_num(tick.value)}")

    def _restore_human_work(self) -> None:
        """Keep what a human already approved (ticks, finished lines), offer agent tick
        pixels as "?" proposals, and start at the first step still needing the human."""
        ticks = (*self.analysis.x_ticks, *self.analysis.y_ticks)
        for step, tick in zip(_CALIB_STEPS, ticks, strict=True):
            if tick.pixel is None:
                continue
            col, row = self._to_pixel(*tick.pixel)
            if tick.origin == "human":
                self._set_calib_point(step, col, row)
            else:
                self._calib_proposals[step] = (col, row)
                axis = "x" if step in (_CALIB_X0, _CALIB_X1) else "y"
                self._set_calib_cross(step, col, row, f"{axis}={_fmt_num(tick.value)}?")

        for idx, line in enumerate(self.analysis.lines):
            if line.origin != "human" or not line.trace_pixels:
                continue
            path = np.array([(row, col) for col, row in line.trace_pixels])
            self._traced[line.label] = path
            self._traced_segs[line.label] = [path]
            self._finished_items[idx] = self._draw_segment(path, self._line_color(idx))

        lines = self.analysis.lines
        self._line_idx = next((i for i, li in enumerate(lines) if li.label not in self._traced), len(lines))
        self._phase = self._next_calib_phase()

    def _set_calib_cross(self, step: str, col: int, row: int, label: str) -> None:
        """(Re)draw the on-image cross marker for one calibration tick, replacing
        any previous marker for that same tick (a human re-clicking it)."""
        for item in self._calib_cross_items.pop(step, []):
            self._scene.removeItem(item)
        self._calib_cross_items[step] = self._add_cross(col, row, label)

    def _on_calib_value_edited(self, step: str, value: float) -> None:
        """A first value for a tick already clicked completes it. A typed correction
        invalidates whatever pixel was already clicked for this tick (it was
        calibrated against the old value), so clear that point and jump back
        to prompt a fresh click."""
        ticks = self.analysis.x_ticks if step in (_CALIB_X0, _CALIB_X1) else self.analysis.y_ticks
        idx = 0 if step in (_CALIB_X0, _CALIB_Y0) else 1
        first_value = ticks[idx].value is None
        ticks[idx].value = None if value == _NO_VALUE else value
        other = ticks[1 - idx].value
        if ticks[idx].value is not None and ticks[idx].value == other:
            self.statusBar().showMessage("The two ticks on an axis need different values.", 5000)
        if first_value:
            if step in self._calib_positions:
                self._complete_calib_step(step, *self._calib_positions[step])
            else:
                self._phase = step
                if step in self._calib_proposals:
                    axis = "x" if step in (_CALIB_X0, _CALIB_X1) else "y"
                    label = f"{axis}={_fmt_num(ticks[idx].value)}?"
                    self._set_calib_cross(step, *self._calib_proposals[step], label)
            self._update_panel()
            return
        ticks[idx].pixel = None

        calib = self._x_calib if step in (_CALIB_X0, _CALIB_X1) else self._y_calib
        calib[idx] = None
        for item in self._calib_cross_items.pop(step, []):
            self._scene.removeItem(item)
        self._calib_positions.pop(step, None)
        self._calib_proposals.pop(step, None)

        self._phase = step
        self._update_panel()

    def _on_x_scale_edited(self, text: str) -> None:
        self.analysis.x_scale = text

    def _on_y_scale_edited(self, text: str) -> None:
        self.analysis.y_scale = text

    def _on_x_label_edited(self, text: str) -> None:
        self.analysis.x_label = text

    def _on_y_label_edited(self, text: str) -> None:
        self.analysis.y_label = text

    def _sync_calib_fields(self) -> None:
        """Keep the always-visible X1/X2/Y1/Y2/scale/label fields matched to
        the model, whether the value last changed via a click or a panel edit."""
        for edit, tick in (
            (self._x1_edit, self.analysis.x_ticks[0]),
            (self._x2_edit, self.analysis.x_ticks[1]),
            (self._y1_edit, self.analysis.y_ticks[0]),
            (self._y2_edit, self.analysis.y_ticks[1]),
        ):
            edit.blockSignals(True)
            edit.setValue(_NO_VALUE if tick.value is None else tick.value)
            edit.blockSignals(False)
        for combo, scale in (
            (self._x_scale_combo, self.analysis.x_scale),
            (self._y_scale_combo, self.analysis.y_scale),
        ):
            combo.blockSignals(True)
            combo.setCurrentText(scale)
            combo.blockSignals(False)
        for edit, text in (
            (self._xlabel_edit, self.analysis.x_label),
            (self._ylabel_edit, self.analysis.y_label),
        ):
            edit.blockSignals(True)
            edit.setText(text)
            edit.blockSignals(False)

    def _on_weight_changed(self, field: str, value: float) -> None:
        """Override just this weight on the current line; the others keep inheriting `params`."""
        self._live_params = self._live_params.model_copy(update={field: value})
        if self._phase == _TRACING:
            setattr(self.analysis.lines[self._line_idx], field, value)
            self._save_analysis()
        if self._phase == _TRACING and len(self._waypoints) >= 2:
            self._retrace_all_segments()

    def _unfinish_current_line_if_needed(self) -> None:
        """Modifying a finished line's waypoints reopens it — only on actual
        edit, not just on navigating to look at it (see `_enter_line`)."""
        label = self.analysis.lines[self._line_idx].label
        if label in self._traced:
            for item in self._finished_items.pop(self._line_idx, []):
                self._scene.removeItem(item)
            del self._traced[label]
            self._traced_segs.pop(label, None)

    def _retrace_all_segments(self) -> None:
        if self._cache is None:
            self.statusBar().showMessage("Computing features (first call may take a moment)…")
            QApplication.processEvents()
            self._cache = build_cache(self.image_rgb, self._cache_params())
            self.statusBar().clearMessage()

        self.statusBar().showMessage("Tracing…")
        QApplication.processEvents()

        trace_params = self._live_params
        if self._simplify_disabled:
            trace_params = trace_params.model_copy(
                update={"use_rdp": False, "use_visvalingam": False}
            )
        if self._linear_only:
            trace_params = trace_params.model_copy(update={"linear_only": True})

        result = trace(
            self.image_rgb,
            self._waypoints,
            trace_params,
            cache=self._cache,
            color=self.analysis.lines[self._line_idx].color,
        )
        self.statusBar().clearMessage()

        self._clear_segment_graphics()
        self._segments = list(result.paths)
        color = self._line_color(self._line_idx)
        for sub_path in result.paths:
            self._segment_items += self._draw_segment(sub_path, color)
        self._last_cost = result.fine_cost
        self._refresh_pixmap()
        self._view.refresh_loupe()

    def _on_bright_ridges_toggled(self, checked: bool) -> None:
        """Global (not per-line) flag baked into the cached ridge strength,
        so flipping it recomputes just that (keeping the embedding, which
        doesn't depend on it). Checkbox reads "Bright background", the
        opposite of the underlying bright_ridges flag, so the mapping is
        inverted here."""
        bright_ridges = not checked
        self.analysis.params.bright_ridges = bright_ridges
        self._save_analysis()
        self._live_params = self._live_params.model_copy(update={"bright_ridges": bright_ridges})
        if self._cache is not None:
            self._cache = self._cache.with_ridge(self.image_rgb, self._cache_params())
        if self._phase == _TRACING and len(self._waypoints) >= 2:
            self._retrace_all_segments()

    def _on_heatmap_toggled(self, checked: bool) -> None:
        self._show_heatmap = checked
        self._refresh_pixmap()

    def _on_simplify_toggled(self, checked: bool) -> None:
        self._simplify_disabled = checked
        if self._phase == _TRACING and len(self._waypoints) >= 2:
            self._retrace_all_segments()

    def _on_linear_toggled(self, checked: bool) -> None:
        self._linear_only = checked
        if self._phase == _TRACING and len(self._waypoints) >= 2:
            self._retrace_all_segments()

    def _refresh_pixmap(self) -> None:
        if self._show_heatmap and self._last_cost is not None:
            pixmap = _cost_to_pixmap(self._last_cost)
        else:
            pixmap = self._base_pixmap
        self._pixmap_item.setPixmap(pixmap)
        self._view.set_source_pixmap(pixmap)
        self._view.refresh_loupe()

    def _draw_segment(self, path: np.ndarray, color: QColor) -> list:
        """Draw a traced (row, col) path in `color`; returns the scene items drawn."""
        items: list = []
        if len(path) < 2:
            return items
        qp = QPainterPath()
        qp.moveTo(path[0, 1], path[0, 0])
        for r, c in path[1:]:
            qp.lineTo(c, r)
        from PyQt6.QtWidgets import QGraphicsPathItem  # noqa: PLC0415

        # Cased line — dark ring, then light ring, then the colored trace —
        # drawn underneath so the trace stays visible over any chart
        # background, not just against its own hue.
        for pen in cased_pens(TRACE_WIDTH):
            halo = QGraphicsPathItem(qp)
            halo.setPen(pen)
            halo.setBrush(QBrush(Qt.BrushStyle.NoBrush))
            self._scene.addItem(halo)
            items.append(halo)

        line_pen = QPen(color, TRACE_WIDTH)
        line_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        line_pen.setCosmetic(True)
        item = QGraphicsPathItem(qp)
        item.setPen(line_pen)
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._scene.addItem(item)
        items.append(item)

        # Positioned via setPos with ItemIgnoresTransformations (see _add_dot),
        # so each marker stays a constant screen size regardless of image resolution.
        dot_r = 2
        for row, col in path:
            dot = self._scene.addEllipse(
                -dot_r, -dot_r, 2 * dot_r, 2 * dot_r,
                QPen(contrast_outline(color), 1), QBrush(color),
            )
            dot.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            dot.setPos(col, row)
            items.append(dot)
        return items

    def _advance(self) -> None:
        next_idx = self._line_idx + 1
        if next_idx >= len(self.analysis.lines):
            self._line_idx = next_idx
            self._phase = _DONE
            self._waypoints = []
            self._last_cost = None
            self._refresh_pixmap()
            self._seed_live_params()
            self._update_panel()
            return
        self._enter_line(next_idx)
        self._update_panel()

    def _enter_line(self, idx: int) -> None:
        """Make line `idx` current, restoring any waypoints already clicked on
        it. A finished line's green trace is left alone (pure inspection) —
        `_unfinish_current_line_if_needed` reopens it only on actual edit."""
        self._clear_line_graphics()
        self._line_idx = idx
        self._phase = _TRACING
        self._waypoints = list(self._line_waypoints.get(idx, []))
        for r, c in self._waypoints:
            self._add_dot(c, r)
        self._last_cost = None
        self._seed_live_params()
        label = self.analysis.lines[idx].label
        if label not in self._traced and len(self._waypoints) >= 2:
            self._retrace_all_segments()
        else:
            self._refresh_pixmap()
            self._view.refresh_loupe()

    # ------------------------------------------------------------------
    # Step navigation (the always-visible step list)
    # ------------------------------------------------------------------

    def _step_label(self, step) -> str:
        if step == _CALIB_X0:
            return f"X: {_fmt_num(self.analysis.x_ticks[0].value)}"
        if step == _CALIB_X1:
            return f"X: {_fmt_num(self.analysis.x_ticks[1].value)}"
        if step == _CALIB_Y0:
            return f"Y: {_fmt_num(self.analysis.y_ticks[0].value)}"
        if step == _CALIB_Y1:
            return f"Y: {_fmt_num(self.analysis.y_ticks[1].value)}"
        return self.analysis.lines[step].label

    def _step_done(self, step) -> bool:
        if step in _CALIB_STEPS:
            i = _CALIB_STEPS.index(step)
            calib = self._x_calib if i < 2 else self._y_calib
            return calib[i % 2] is not None
        return self.analysis.lines[step].label in self._traced

    def _step_current(self, step) -> bool:
        if step in _CALIB_STEPS:
            return self._phase == step
        return self._phase == _TRACING and self._line_idx == step

    def _step_color(self, step) -> QColor:
        """Swatch color for a step row: the accent color for calibration
        ticks (matching the on-image cross markers), the line's own color
        for tracing steps."""
        if step in _CALIB_STEPS:
            return ACCENT_COLOR
        return self._line_color(step)

    def _line_color(self, idx: int) -> QColor:
        """Display color for line `idx`: parsed from its color_hint when it
        names a recognized color, else the fallback palette by index."""
        hint = self.analysis.lines[idx].color_hint
        return _parse_hint_color(hint) or _LINE_COLORS[idx % len(_LINE_COLORS)]

    def _step_detail(self, step) -> str:
        """Instructions for the current step, shown inline in its row.

        Only called for the current step -- a non-active row's one-line label
        is enough on its own, so this is the single place per-step
        instruction text lives (no separate always-visible prose block).
        """
        if step in _CALIB_STEPS:
            ticks = self.analysis.x_ticks if step in (_CALIB_X0, _CALIB_X1) else self.analysis.y_ticks
            idx = 0 if step in (_CALIB_X0, _CALIB_Y0) else 1
            tick = ticks[idx]
            if tick.value is None:
                field = ("X1", "X2", "Y1", "Y2")[_CALIB_STEPS.index(step)]
                if step in self._calib_positions:
                    return f"Type the clicked tick's value into <b>{field}</b> below."
                axis = "x" if step in (_CALIB_X0, _CALIB_X1) else "y"
                return (
                    f"Click a clearly labeled tick on the {axis} axis (far from the other one), "
                    f"then type its value into <b>{field}</b> below."
                )
            if step in self._calib_proposals:
                return (
                    f"Suggested position for <b>{_fmt_num(tick.value)}</b> is marked "
                    f"with <b>?</b>. Press <b>Enter</b> to accept, or click the tick to correct it."
                )
            return f"Click the tick marked <b>{_fmt_num(tick.value)}</b> on the image."
        line = self.analysis.lines[step]
        return (
            f'<i>{line.color_hint}</i><br>'
            f"Click waypoints along the line, or keep the ones shown.<br>"
            f"<b>Enter</b> finish &nbsp; <b>Z</b> undo"
        )

    def _build_step_row(self, step, status: str, current: bool) -> QWidget:
        row = QWidget()
        if current:
            row.setStyleSheet("background-color: #e4ecfc; border-radius: 6px;")
        header = QHBoxLayout(row)
        header.setContentsMargins(6, 4, 6, 4)
        header.setSpacing(6)

        glyph, color = _STEP_STATUS_STYLE[status]
        icon = QLabel(glyph)
        icon.setFixedWidth(16)
        icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        icon.setStyleSheet(f"color: {color};")
        header.addWidget(icon)

        swatch = QLabel()
        swatch.setFixedSize(10, 10)
        swatch.setStyleSheet(
            f"background-color: {self._step_color(step).name()}; border-radius: 2px;"
        )
        header.addWidget(swatch)

        title = QLabel(self._step_label(step))
        f = title.font()
        f.setBold(current)
        title.setFont(f)
        header.addWidget(title, stretch=1)

        if step not in _CALIB_STEPS:
            delete = QToolButton()
            delete.setText("✕")
            delete.setToolTip("Delete this line and its trace")
            delete.setAutoRaise(True)
            # Deferred: deleting rebuilds the list, which destroys this button mid-signal.
            delete.clicked.connect(lambda: QTimer.singleShot(0, lambda: self._delete_line(step)))
            header.addWidget(delete)

        return row

    def _build_step_group_header(self, text: str) -> QWidget:
        label = QLabel(text)
        label.setContentsMargins(6, 6, 6, 2)
        label.setStyleSheet("color: #7a8290; font-weight: 600; font-size: 9pt;")
        return label

    def _add_step_row(self, step, current_row: list) -> None:
        """Append one selectable step row; `current_row[0]` is updated in
        place so the caller can track it across the calibration/tracing
        groups without the helper needing to return a running index."""
        current = self._step_current(step)
        if current:
            current_row[0] = self._step_list.count()
            status = "current"
        elif self._step_done(step):
            status = "done"
        else:
            status = "pending"

        item = QListWidgetItem()
        item.setData(Qt.ItemDataRole.UserRole, step)
        row_widget = self._build_step_row(step, status, current)
        self._step_list.addItem(item)
        item.setSizeHint(row_widget.sizeHint())
        self._step_list.setItemWidget(item, row_widget)

    def _add_step_group_header(self, text: str) -> None:
        item = QListWidgetItem()
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        header_widget = self._build_step_group_header(text)
        self._step_list.addItem(item)
        item.setSizeHint(header_widget.sizeHint())
        self._step_list.setItemWidget(item, header_widget)

    def _refresh_step_list(self) -> None:
        self._step_list.blockSignals(True)
        self._step_list.clear()
        current_row = [0]

        self._add_step_group_header("Calibration")
        for step in _CALIB_STEPS:
            self._add_step_row(step, current_row)

        self._add_step_group_header("Tracing")
        for step in range(len(self.analysis.lines)):
            self._add_step_row(step, current_row)
        add_item = QListWidgetItem("  +  Add line")
        add_item.setData(Qt.ItemDataRole.UserRole, _ADD_LINE)
        add_item.setForeground(QColor("#2f6feb"))
        self._step_list.addItem(add_item)

        self._step_list.setCurrentRow(current_row[0])
        self._step_list.blockSignals(False)

    def _on_step_clicked(self, item: QListWidgetItem) -> None:
        step = item.data(Qt.ItemDataRole.UserRole)
        if step is None:
            return  # group header row, not a step
        if step == _ADD_LINE:
            self._on_add_line()
            self._refresh_step_list()  # re-select the current step if the dialog was cancelled
            return
        self._jump_to_step(step)

    def _jump_to_step(self, step) -> None:
        if step in _CALIB_STEPS:
            self._phase = step
        else:
            self._enter_line(step)
        self._update_panel()

    def _clear_line_graphics(self) -> None:
        self._clear_segment_graphics()
        for item in self._waypoint_items:
            self._scene.removeItem(item)
        self._waypoint_items = []

    def _clear_segment_graphics(self) -> None:
        for item in self._segment_items:
            self._scene.removeItem(item)
        self._segment_items = []
        self._segments = []

    def _clear_waypoint_markers(self) -> None:
        for item in self._waypoint_items:
            self._scene.removeItem(item)
        self._waypoint_items = []

    # ------------------------------------------------------------------
    # Graphics helpers
    # ------------------------------------------------------------------

    def _get_loupe_segments(self) -> list:
        result = []
        for idx, li in enumerate(self.analysis.lines):
            if li.label in self._traced_segs:
                color = self._line_color(idx)
                for seg in self._traced_segs[li.label]:
                    result.append((seg, color))
        if self._segments and self._phase == _TRACING:
            color = self._line_color(self._line_idx)
            for seg in self._segments:
                result.append((seg, color))
        return result

    def _add_cross(self, col: int, row: int, label: str) -> list:
        # Geometry is centered on the local origin and positioned via setPos, with
        # ItemIgnoresTransformations, so the marker stays a constant screen size
        # regardless of the view's fit-to-window scale (which varies with image resolution).
        s = 14
        pen = QPen(ACCENT_COLOR, 3)
        items = []
        for item in (
            self._scene.addLine(-s, 0, s, 0, pen),
            self._scene.addLine(0, -s, 0, s, pen),
        ):
            item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
            item.setPos(col, row)
            items.append(item)

        f = QFont()
        f.setBold(True)
        f.setPointSize(12)
        t = self._scene.addText(label, f)
        t.setDefaultTextColor(ACCENT_COLOR)
        t.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        t.setPos(col, row)
        t.setTransform(QTransform().translate(s + 3, -10))
        items.append(t)
        return items

    def _add_dot(self, col: int, row: int) -> None:
        r = 6
        color = self._line_color(self._line_idx)
        item = self._scene.addEllipse(
            -r, -r, 2 * r, 2 * r, QPen(contrast_outline(color), 1.5), QBrush(color)
        )
        item.setFlag(QGraphicsItem.GraphicsItemFlag.ItemIgnoresTransformations)
        item.setPos(col, row)
        self._waypoint_items.append(item)

    # ------------------------------------------------------------------
    # Panel text
    # ------------------------------------------------------------------

    def _update_panel(self) -> None:
        self._sync_calib_fields()

        if self._phase == _DONE and not self.analysis.lines:
            self._instruction_label.setText("Calibrated. Click <b>+ Add line</b> in the list for each series to trace.")
        elif self._phase == _DONE:
            self._instruction_label.setText(
                "All steps complete. Export CSV, add another line, or click any step above to adjust it."
            )
        else:
            current_step = self._phase if self._phase in _CALIB_STEPS else self._line_idx
            self._instruction_label.setText(self._step_detail(current_step))

        in_tracing = self._phase == _TRACING
        in_calib = self._phase in _CALIB_STEPS
        self._accept_btn.setText("Accept Tick  [Enter]" if in_calib else "Finish Line  [Enter]")
        self._accept_btn.setEnabled(
            in_tracing and bool(self._waypoints) or self._phase in self._calib_proposals
        )
        self._undo_btn.setEnabled(in_tracing and bool(self._waypoints))
        self._save_btn.setEnabled(bool(self._traced))
        # Ridge/color/embedding weights, simplification and the cost heatmap
        # are all no-ops once linear-only mode skips tracing entirely.
        tracing_params_active = in_tracing and not self._linear_only
        self._w_ridge_spin.setEnabled(tracing_params_active)
        self._w_color_spin.setEnabled(tracing_params_active)
        self._w_emb_spin.setEnabled(tracing_params_active)
        self._bright_ridges_check.setEnabled(tracing_params_active)
        self._heatmap_check.setEnabled(tracing_params_active)
        self._simplify_check.setEnabled(tracing_params_active)
        self._linear_check.setEnabled(in_tracing)

        # State determines which middle-section group is exposed.
        self._calib_params_group.setVisible(in_calib)
        self._line_weights_group.setVisible(in_tracing)
        self._global_toggles_group.setVisible(in_tracing)

        self._refresh_step_list()
        self._save_analysis()

    def _save_analysis(self) -> None:
        """Write the human's edits (ticks, waypoints, weights, labels, traces) back to the analysis JSON."""
        if self._analysis_path is None:
            return
        for idx, line in enumerate(self.analysis.lines):
            if line.origin != "human":
                continue  # keep the agent's estimates; they are snapped anew on each open
            waypoints = self._line_waypoints.get(idx)
            line.waypoints = [(col, row) for row, col in waypoints] if waypoints else None
        store_traces(self.analysis, self._traced)
        self._analysis_path.write_text(self.analysis.model_dump_json(indent=2), encoding="utf-8")

    def closeEvent(self, event) -> None:
        self._save_analysis()
        super().closeEvent(event)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def store_traces(analysis: GraphAnalysis, traced: dict[str, np.ndarray]) -> None:
    """Set each line's trace_pixels from its traced (row, col) path, and its data-space
    trace via `to_data` using the analysis's tick pixels (None while any tick lacks one).
    No Qt, so it's testable headlessly."""
    (x0, x1), (y0, y1) = analysis.x_ticks, analysis.y_ticks
    calibrated = all(t.pixel is not None and t.value is not None for t in (x0, x1, y0, y1))
    for line in analysis.lines:
        path = traced.get(line.label)
        line.trace_pixels = [(int(col), int(row)) for row, col in path] if path is not None else None
        if path is None or not calibrated:
            line.trace = None
            continue
        x_calib = ((x0.pixel[0], x0.value), (x1.pixel[0], x1.value))
        y_calib = ((y0.pixel[1], y0.value), (y1.pixel[1], y1.value))
        points = (to_data(col, row, x_calib, y_calib, analysis.x_scale, analysis.y_scale) for row, col in path)
        line.trace = [(float(f"{x:.6g}"), float(f"{y:.6g}")) for x, y in points]


def write_csv(path: Path, analysis: GraphAnalysis, image_path: str | None = None) -> None:
    """Export each line's data-space trace (see `store_traces`) as a CSV with a metadata header."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        if analysis.title:
            f.write(f"# title: {analysis.title}\n")
        if image_path:
            f.write(f"# source: {Path(image_path).name}\n")
        f.write(f"# extracted: {datetime.date.today()}\n")
        if analysis.x_label:
            f.write(f"# x_label: {analysis.x_label}\n")
        if analysis.y_label:
            f.write(f"# y_label: {analysis.y_label}\n")
        f.write(f"# x_scale: {analysis.x_scale}\n")
        f.write(f"# y_scale: {analysis.y_scale}\n")
        for li in analysis.lines:
            f.write(f"# line.{li.label}: {li.color_hint}\n")
        writer = csv.writer(f)
        writer.writerow(["line", "x", "y"])
        for li in analysis.lines:
            for x, y in li.trace or []:
                writer.writerow([li.label, f"{x:.6g}", f"{y:.6g}"])


def _to_pixmap(arr: np.ndarray) -> QPixmap:
    arr = np.ascontiguousarray(arr)
    h, w = arr.shape[:2]
    qimg = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_RGB888)
    return QPixmap.fromImage(qimg.copy())


# Inferno-like colormap control points (low cost = dark, high cost = bright yellow).
_HEATMAP_STOPS = [0.0, 0.25, 0.5, 0.75, 1.0]
_HEATMAP_COLORS = np.array([
    [0, 0, 4], [87, 16, 110], [188, 55, 84], [249, 142, 8], [252, 255, 164],
], dtype=np.float32)


def _cost_to_pixmap(cost: np.ndarray) -> QPixmap:
    lo, hi = float(cost.min()), float(cost.max())
    norm = (cost - lo) / (hi - lo) if hi - lo > 1e-8 else np.zeros_like(cost)
    channels = [np.interp(norm.ravel(), _HEATMAP_STOPS, _HEATMAP_COLORS[:, i]) for i in range(3)]
    rgb = np.stack(channels, axis=-1).reshape(*cost.shape, 3).astype(np.uint8)
    return _to_pixmap(rgb)
