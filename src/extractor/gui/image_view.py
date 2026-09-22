"""Chart image view with a loupe magnifier — self-contained, no tracing logic.

Renders the chart image, forwards clicks to a caller-supplied handler, and
tracks the mouse with a circular magnifier so precise clicks are possible
even when the image is scaled down to fit the window.
"""
from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QCursor, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QGraphicsScene, QGraphicsView

# Magenta essentially never appears as an axis or data-line color in real
# charts, so it stays visible against any chart content on a white background.
# Used for every marker the app itself overlays (calibration crosses/labels,
# loupe crosshair) — never for traced data, which needs per-line colors.
ACCENT_COLOR = QColor(255, 0, 180)

_LOUPE_SIZE = 100       # display size of the loupe overlay in pixels
_LOUPE_CAPTURE = 20     # source-image pixels captured per axis (=> 5× magnification)

TRACE_WIDTH = 3.0  # screen-pixel width of a traced line's colored core (cosmetic)


def contrast_outline(color: QColor) -> QColor:
    """Black or white, whichever contrasts more against `color` — used to halo
    trace markers so they stay visible even when a line's own color matches
    the chart's data line underneath it."""
    luminance = 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()
    return QColor(0, 0, 0) if luminance > 140 else QColor(255, 255, 255)


def cased_pens(width: float) -> tuple[QPen, QPen]:
    """A dark ring pen and a light ring pen to stroke (dark first, then light)
    under a colored trace of the given width. Unlike `contrast_outline`, which
    only contrasts the line's own hue, having both a dark and a light ring
    guarantees an edge against any chart background — gridlines, text, or
    other data of either tone.

    Cosmetic, so the ring stays the given width in screen pixels regardless
    of the view's fit-to-window scale (which varies with image resolution).
    Sized so each ring shows as a clearly visible band once the colored trace
    is drawn on top, not just a hairline sliver."""
    dark = QPen(QColor(0, 0, 0), width + 5)
    light = QPen(QColor(255, 255, 255), width + 2.5)
    for pen in (dark, light):
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCosmetic(True)
    return dark, light


class ImageView(QGraphicsView):
    def __init__(self, scene: QGraphicsScene, on_click, source_pixmap: QPixmap, get_segments=None) -> None:
        super().__init__(scene)
        self._on_click = on_click
        self._source_pixmap = source_pixmap
        self._get_segments = get_segments
        self._fit_item = None
        self._last_scene_pos = None
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setMouseTracking(True)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

    def set_source_pixmap(self, pixmap: QPixmap) -> None:
        self._source_pixmap = pixmap

    def set_fit_item(self, item) -> None:
        self._fit_item = item
        self.fitInView(item, Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_item is not None:
            self.fitInView(self._fit_item, Qt.AspectRatioMode.KeepAspectRatio)

    def wheelEvent(self, event) -> None:
        pass  # zoom disabled — use the loupe for precision

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            sp = self.mapToScene(event.position().toPoint())
            self._on_click(sp.x(), sp.y())
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        scene_pos = self.mapToScene(event.position().toPoint())
        self._last_scene_pos = scene_pos
        self._update_loupe_cursor(scene_pos)
        super().mouseMoveEvent(event)

    def refresh_loupe(self) -> None:
        if self._last_scene_pos is not None:
            self._update_loupe_cursor(self._last_scene_pos)

    def leaveEvent(self, event) -> None:
        self.setCursor(Qt.CursorShape.ArrowCursor)
        super().leaveEvent(event)

    def keyPressEvent(self, event) -> None:
        event.ignore()

    def _update_loupe_cursor(self, scene_pos) -> None:
        half = _LOUPE_CAPTURE // 2
        ox = scene_pos.x() - half
        oy = scene_pos.y() - half
        crop = self._source_pixmap.copy(
            int(round(scene_pos.x())) - half,
            int(round(scene_pos.y())) - half,
            _LOUPE_CAPTURE, _LOUPE_CAPTURE,
        )
        scaled = crop.scaled(
            _LOUPE_SIZE, _LOUPE_SIZE,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            Qt.TransformationMode.FastTransformation,
        )

        # Composite onto a transparent canvas clipped to a circle so the
        # loupe reads as a round lens rather than a square patch.
        result = QPixmap(_LOUPE_SIZE, _LOUPE_SIZE)
        result.fill(Qt.GlobalColor.transparent)
        painter = QPainter(result)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        lens = QPainterPath()
        lens.addEllipse(2, 2, _LOUPE_SIZE - 4, _LOUPE_SIZE - 4)
        painter.setClipPath(lens)
        painter.drawPixmap(0, 0, scaled)

        if self._get_segments is not None:
            scale = _LOUPE_SIZE / _LOUPE_CAPTURE
            for path_arr, color in self._get_segments():
                if len(path_arr) < 2:
                    continue
                lx = (path_arr[:, 1] - ox) * scale
                ly = (path_arr[:, 0] - oy) * scale
                qpath = QPainterPath()
                qpath.moveTo(float(lx[0]), float(ly[0]))
                for i in range(1, len(lx)):
                    qpath.lineTo(float(lx[i]), float(ly[i]))

                dark_pen, light_pen = cased_pens(TRACE_WIDTH)
                painter.setPen(dark_pen)
                painter.drawPath(qpath)
                painter.setPen(light_pen)
                painter.drawPath(qpath)

                trace_pen = QPen(color, TRACE_WIDTH)
                trace_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(trace_pen)
                painter.drawPath(qpath)
        painter.setClipping(False)

        cx = cy = _LOUPE_SIZE // 2
        gap, reach = 5, 18
        painter.setPen(QPen(ACCENT_COLOR, 1))
        painter.drawLine(cx - reach, cy, cx - gap, cy)
        painter.drawLine(cx + gap, cy, cx + reach, cy)
        painter.drawLine(cx, cy - reach, cx, cy - gap)
        painter.drawLine(cx, cy + gap, cx, cy + reach)

        # Two-tone ring so the lens boundary is visible against any background.
        painter.setPen(QPen(QColor(30, 30, 30, 200), 3))
        painter.drawEllipse(2, 2, _LOUPE_SIZE - 4, _LOUPE_SIZE - 4)
        painter.setPen(QPen(QColor(255, 255, 255, 220), 1.5))
        painter.drawEllipse(2, 2, _LOUPE_SIZE - 4, _LOUPE_SIZE - 4)
        painter.end()

        # Hotspot at centre so the click registers at the crosshair
        self.setCursor(QCursor(result, cx, cy))
