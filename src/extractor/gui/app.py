"""Interactive graph-tracing Qt window.

Receives a pre-parsed GraphAnalysis (axis ticks, line labels, tracing params)
and guides the user through calibration and line tracing, then saves a CSV.

Can be driven by the CLI (`cli.py`) or any other caller.
"""
from __future__ import annotations

import csv
import datetime
import re
from pathlib import Path

import numpy as np
from PyQt6.QtCore import Qt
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
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from extractor.gui.calibration import to_data
from extractor.gui.image_view import ACCENT_COLOR, TRACE_WIDTH, ImageView, cased_pens, contrast_outline
from extractor.processing.pathfinding import PathfindingCache, TracerParams
from extractor.processing.tracer import build_cache, trace
from extractor.schema import GraphAnalysis

_CALIB_X0, _CALIB_X1 = "calib_x0", "calib_x1"
_CALIB_Y0, _CALIB_Y1 = "calib_y0", "calib_y1"
_TRACING, _DONE = "tracing", "done"
_CALIB_STEPS = (_CALIB_X0, _CALIB_X1, _CALIB_Y0, _CALIB_Y1)

# Step-list row status -> (glyph, color). Kept together since every row picks
# exactly one of these to render its status column.
_STEP_STATUS_STYLE = {
    "current": ("▶", "#2f6feb"),   # ▶ blue
    "done": ("✓", "#2f9e44"),      # ✓ green
    "skipped": ("–", "#9aa1ad"),   # – gray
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


def _fmt_num(v: float) -> str:
    return f"{v:g}"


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
    ) -> None:
        super().__init__()
        self.image_rgb = image_rgb
        self.analysis = analysis
        self.output_path = output_path
        self._image_path = image_path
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
        self._skipped: set[str] = set()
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
        self._finished_items: dict[int, list] = {}
        self._calib_positions: dict[str, tuple[int, int]] = {}
        self._calib_cross_items: dict[str, list] = {}

        self._setup_ui()
        self._seed_live_params()
        self._update_panel()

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
        spin.setRange(-1e9, 1e9)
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
        self, minimum: float, maximum: float, step: float, decimals: int, handler=None
    ) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        spin.valueChanged.connect(handler or self._on_params_changed)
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
        self._w_ridge_spin = self._build_param_spin(0.0, 20.0, 0.5, 1)
        params_form.addRow("Ridge weight", self._w_ridge_spin)
        self._w_color_spin = self._build_param_spin(0.0, 20.0, 0.5, 1)
        params_form.addRow("Color weight", self._w_color_spin)
        self._w_emb_spin = self._build_param_spin(0.0, 20.0, 0.5, 1)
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

        self._skip_btn = QPushButton("Skip Line  [S]")
        self._finish_btn = QPushButton("Finish Line  [F]")
        self._undo_btn = QPushButton("Undo Waypoint  [Z]")
        self._save_btn = QPushButton("💾  Save CSV")
        self._save_btn.setObjectName("saveButton")

        for btn in (self._skip_btn, self._finish_btn, self._undo_btn):
            btn.setFixedHeight(34)
        self._save_btn.setFixedHeight(42)
        sf = QFont()
        sf.setPointSize(11)
        sf.setBold(True)
        self._save_btn.setFont(sf)

        self._skip_btn.clicked.connect(self._on_skip)
        self._finish_btn.clicked.connect(self._on_finish)
        self._undo_btn.clicked.connect(self._on_undo)
        self._save_btn.clicked.connect(self._on_save)

        for btn in (self._skip_btn, self._finish_btn, self._undo_btn, self._save_btn):
            bv.addWidget(btn)
        return bottom

    def keyPressEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key.Key_S and self._phase == _TRACING:
            self._on_skip()
        elif key == Qt.Key.Key_F:
            self._on_finish()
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

    def _on_click(self, scene_x: float, scene_y: float) -> None:
        col = int(max(0, min(scene_x, self._w - 1)))
        row = int(max(0, min(scene_y, self._h - 1)))

        if self._phase in _CALIB_STEPS:
            self._set_calib_point(self._phase, col, row)
            self._phase = self._next_calib_phase()
        elif self._phase == _TRACING:
            self._unfinish_current_line_if_needed()
            self._waypoints.append((row, col))
            self._add_dot(col, row)
            self._line_waypoints[self._line_idx] = list(self._waypoints)
            if len(self._waypoints) >= 2:
                self._retrace_all_segments()

        self._update_panel()

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------

    def _on_skip(self) -> None:
        if self._phase != _TRACING:
            return
        self._skipped.add(self.analysis.lines[self._line_idx].label)
        self._line_waypoints.pop(self._line_idx, None)
        self._clear_line_graphics()
        self._advance()

    def _on_finish(self) -> None:
        if self._phase != _TRACING or not self._waypoints:
            return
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
                "Finish calibrating all four axis ticks before saving.",
            )
            return
        write_csv(
            Path(self.output_path), self.analysis, self._traced,
            tuple(self._x_calib), tuple(self._y_calib), self._image_path,
        )
        QMessageBox.information(self, "Saved", f"Traces written to:\n{self.output_path}")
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

    def _set_calib_point(self, step: str, col: int, row: int) -> None:
        self._calib_positions[step] = (col, row)
        if step == _CALIB_X0:
            value = self.analysis.x_ticks[0].value
            self._x_calib[0] = (col, value)
            self._set_calib_cross(step, col, row, f"x={_fmt_num(value)}")
        elif step == _CALIB_X1:
            value = self.analysis.x_ticks[1].value
            self._x_calib[1] = (col, value)
            self._set_calib_cross(step, col, row, f"x={_fmt_num(value)}")
        elif step == _CALIB_Y0:
            value = self.analysis.y_ticks[0].value
            self._y_calib[0] = (row, value)
            self._set_calib_cross(step, col, row, f"y={_fmt_num(value)}")
        elif step == _CALIB_Y1:
            value = self.analysis.y_ticks[1].value
            self._y_calib[1] = (row, value)
            self._set_calib_cross(step, col, row, f"y={_fmt_num(value)}")

    def _set_calib_cross(self, step: str, col: int, row: int, label: str) -> None:
        """(Re)draw the on-image cross marker for one calibration tick, replacing
        any previous marker for that same tick (a human re-clicking it)."""
        for item in self._calib_cross_items.pop(step, []):
            self._scene.removeItem(item)
        self._calib_cross_items[step] = self._add_cross(col, row, label)

    def _on_calib_value_edited(self, step: str, value: float) -> None:
        """A typed correction invalidates whatever pixel was already clicked
        for this tick (it was calibrated against the old value), so clear
        that point and jump back to prompt a fresh click."""
        ticks = self.analysis.x_ticks if step in (_CALIB_X0, _CALIB_X1) else self.analysis.y_ticks
        idx = 0 if step in (_CALIB_X0, _CALIB_Y0) else 1
        ticks[idx].value = value

        calib = self._x_calib if step in (_CALIB_X0, _CALIB_X1) else self._y_calib
        calib[idx] = None
        for item in self._calib_cross_items.pop(step, []):
            self._scene.removeItem(item)
        self._calib_positions.pop(step, None)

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
            edit.setValue(tick.value)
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

    def _on_params_changed(self) -> None:
        self._live_params = self._live_params.model_copy(update={
            "w_ridge": self._w_ridge_spin.value(),
            "w_color": self._w_color_spin.value(),
            "w_emb": self._w_emb_spin.value(),
        })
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
        )
        self.statusBar().clearMessage()

        self._clear_segment_graphics()
        self._segments = list(result.paths)
        for sub_path in result.paths:
            self._draw_segment(sub_path)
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

    def _draw_segment(self, path: np.ndarray) -> None:
        if len(path) < 2:
            return
        color = self._line_color(self._line_idx)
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
            self._segment_items.append(halo)

        line_pen = QPen(color, TRACE_WIDTH)
        line_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        line_pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        line_pen.setCosmetic(True)
        item = QGraphicsPathItem(qp)
        item.setPen(line_pen)
        item.setBrush(QBrush(Qt.BrushStyle.NoBrush))
        self._scene.addItem(item)
        self._segment_items.append(item)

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
            self._segment_items.append(dot)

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

    def _step_skipped(self, step) -> bool:
        return step not in _CALIB_STEPS and self.analysis.lines[step].label in self._skipped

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
            return f"Click the tick marked <b>{_fmt_num(tick.value)}</b> on the image."
        line = self.analysis.lines[step]
        return (
            f'<i>{line.color_hint}</i><br>'
            f"Click waypoints along the line.<br>"
            f"<b>F</b> finish &nbsp; <b>S</b> skip &nbsp; <b>Z</b> undo"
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
        elif self._step_skipped(step):
            status = "skipped"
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

        self._step_list.setCurrentRow(current_row[0])
        self._step_list.blockSignals(False)

    def _on_step_clicked(self, item: QListWidgetItem) -> None:
        step = item.data(Qt.ItemDataRole.UserRole)
        if step is None:
            return  # group header row, not a step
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

        if self._phase == _DONE:
            self._instruction_label.setText(
                "All steps complete. Click Save, or click any step above to adjust it."
            )
        else:
            current_step = self._phase if self._phase in _CALIB_STEPS else self._line_idx
            self._instruction_label.setText(self._step_detail(current_step))

        in_tracing = self._phase == _TRACING
        in_calib = self._phase in _CALIB_STEPS
        self._skip_btn.setEnabled(in_tracing)
        self._finish_btn.setEnabled(in_tracing and bool(self._waypoints))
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


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def write_csv(
    path: Path,
    analysis: GraphAnalysis,
    traced: dict[str, np.ndarray],
    x_calib: tuple[tuple[int, float], tuple[int, float]],
    y_calib: tuple[tuple[int, float], tuple[int, float]],
    image_path: str | None = None,
) -> None:
    """Write traced (row, col) pixel paths as a data-space CSV, via `to_data`.

    No Qt dependency — pulled out of `TracingApp._on_save` so the whole
    calibrate -> trace -> save pipeline is testable headlessly.
    """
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
        for label, pixels in traced.items():
            for row, col in pixels:
                x, y = to_data(col, row, x_calib, y_calib, analysis.x_scale, analysis.y_scale)
                writer.writerow([label, f"{x:.6g}", f"{y:.6g}"])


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
