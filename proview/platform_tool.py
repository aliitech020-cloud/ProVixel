"""'Copy platform' box: copy a good implant seat (hole + cone), click a damaged one, replace it."""
from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .diagnostics import log
from .hole_tool import click_model
from .mesh import transform_points
from .perfect_hole import Hole, HoleError, find_hole, frame
from .platform_copy import PlatformError, copy_platform, measure_platform, replace_platform, seat_platform

ERRORS = (PlatformError, HoleError)


class _Clicks:
    """A click chooses the seat; dragging turns the camera as usual."""

    def __init__(self, box):
        self.box = box
        self._press = None

    def on_press(self, x, y, ctrl, shift, repeat):
        self._press = (x, y)
        return False

    def on_move(self, x, y, ctrl, shift):
        return False

    def on_release(self, x, y, ctrl, shift):
        p, self._press = self._press, None
        if p is not None and abs(p[0] - x) + abs(p[1] - y) < 4:
            self.box.pick(x, y)
        return False

    def on_wheel(self, direction):
        return False


class PlatformBox(QGroupBox):
    TITLE = "Copy platform"
    STEPS = (("1. Copy a seat", "Look into the good seat from outside, then click the wall of its hole or cone",
              "Look into the good seat from outside and click its wall."),
             ("2. Place on a hole", "Look into the damaged seat from outside, then click the wall of its hole or cone",
              "Look into the seat to be replaced from outside and click its wall."))
    SIZE = ("Copy diameter", 1.0, 16.0, 0.1, " mm", "How much around the hole is copied")
    DEPTH = ("Copy depth", 0.2, 12.0, 0.1, " mm",
             "How far down the hole is copied, measured from the place that was clicked")
    REPLACE = ("3. Replace the old seat", "Cuts the old seat out and joins the copy in its place (Ctrl+Z undoes it)")
    HINT = "Copy a good seat, then place it where a damaged one is."

    def __init__(self, viewer, get_models, push_undo, on_change, status, on_start=lambda: None, parent=None):
        super().__init__(self.TITLE, parent)
        self.viewer = viewer
        self.get_models = get_models
        self.push_undo = push_undo
        self.on_change = on_change
        self.status = status
        self.on_start = on_start
        self.picker = _Clicks(self)
        self.platform = None  # the copy; it stays until another one is copied
        self._source = None  # (mesh, hole, model matrix) it was taken from
        self._target = None  # (model, mesh, seat as it was matched)
        self._actor = None
        lay = QVBoxLayout(self)
        grid = QGridLayout()
        self.copy_btn, self.place_btn = (QPushButton(text) for text, _tip, _todo in self.STEPS)
        for i, b in enumerate((self.copy_btn, self.place_btn)):
            b.setToolTip(self.STEPS[i][1])
            b.setCheckable(True)
            grid.addWidget(b, 0, i)
        self.copy_btn.toggled.connect(lambda on: self._toggle(self.copy_btn, self.place_btn, on))
        self.place_btn.toggled.connect(lambda on: self._toggle(self.place_btn, self.copy_btn, on))
        self.size = self._spin(grid, 1, *self.SIZE)
        self.depth = self._spin(grid, 2, *self.DEPTH)
        self.lift = self._spin(grid, 3, "Move up / down", -3.0, 3.0, 0.01, " mm", "Corrects the height of the placed copy")
        self.turn = self._spin(grid, 4, "Turn", -180.0, 180.0, 1.0, " °", "Turns the placed copy about its axis")
        for w in (self.size, self.depth):
            w.setKeyboardTracking(False)
            w.valueChanged.connect(lambda _v: self._copy())
        for w in (self.lift, self.turn):
            w.valueChanged.connect(lambda _v: self._draw())
        lay.addLayout(grid)
        self._extra(lay)
        self.apply_btn = QPushButton(self.REPLACE[0])
        self.apply_btn.setProperty("primary", True)
        self.apply_btn.setToolTip(self.REPLACE[1])
        self.apply_btn.clicked.connect(lambda _=False: self.apply())
        lay.addWidget(self.apply_btn)
        self.info = QLabel(self.HINT)
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#8c929c; font-size:11px;")
        lay.addWidget(self.info)
        self._draw()

    def _extra(self, lay):
        """More controls above the last button."""

    def _spin(self, grid, row, text, lo, hi, step, suffix, tip):
        w = QDoubleSpinBox()
        w.setRange(lo, hi)
        w.setSingleStep(step)
        w.setDecimals(2)
        w.setSuffix(suffix)
        w.setToolTip(tip)
        grid.addWidget(QLabel(text), row, 0)
        grid.addWidget(w, row, 1)
        return w

    @staticmethod
    def _set(spin, value):
        spin.blockSignals(True)
        spin.setValue(value)
        spin.blockSignals(False)

    # ------------------------------------------------------------ state
    def _toggle(self, button, other, on):
        if on:
            other.setChecked(False)
            self.on_start()
            self.viewer.style.tool = self.picker
            self._target = None
            self.info.setText(self.STEPS[0 if button is self.copy_btn else 1][2])
        elif not other.isChecked():
            if self.viewer.style.tool is self.picker:
                self.viewer.style.tool = None
            self._target = None
        self._draw()

    def stop(self):
        self.copy_btn.setChecked(False)
        self.place_btn.setChecked(False)

    def refresh(self):
        """The model may have been changed, moved or removed by something else."""
        if self._target and (self._target[0] not in self.get_models() or self._target[0].mesh is not self._target[1]):
            self._target = None
        self._draw()

    def _source_pose(self):
        h = self._source[1]
        return frame(h.axis), h.centre

    def _seat(self):
        return self._target[2].moved(self.lift.value(), self.turn.value())

    def _draw(self):
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        from .base_planes import _polydata

        if self._actor is not None:
            self.viewer.ren.RemoveActor(self._actor)
            self._actor = None
        copying = self.copy_btn.isChecked() and self._source is not None
        placed = self._target is not None
        self.place_btn.setEnabled(self.platform is not None)
        for w in (self.size, self.depth):
            w.setEnabled(copying)
        for w in (self.lift, self.turn, self.apply_btn):
            w.setEnabled(placed)
        v = None
        if self.platform is not None and placed:
            s = self._seat()
            v = transform_points(self._target[0].matrix, self.platform.v @ s.F + s.centre)
        elif self.platform is not None and copying:
            F, centre = self._source_pose()
            v = transform_points(self._source[2], self.platform.v @ F + centre)
        if v is not None:
            mp = vtkPolyDataMapper()
            mp.SetInputData(_polydata(v, self.platform.f))
            mp.SetResolveCoincidentTopologyToPolygonOffset()
            mp.SetRelativeCoincidentTopologyPolygonOffsetParameters(-2, -2)
            a = vtkActor()
            a.SetMapper(mp)
            p = a.GetProperty()
            p.SetColor(*((0.2, 0.85, 0.45) if placed else (0.15, 0.8, 1.0)))
            p.SetOpacity(0.75)
            a.PickableOff()
            self.viewer.ren.AddActor(a)
            self._actor = a
        self.viewer.render()

    def _busy(self, fn):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn()
        finally:
            QApplication.restoreOverrideCursor()

    def _say(self, text):
        self.info.setText(text)
        self.status(text)

    def _failed(self, what, exc):
        if isinstance(exc, ERRORS):
            self._say(f"{exc}.")
        else:
            log(f"{self.TITLE}, {what}: " + traceback.format_exc())
            self._say(f"Not possible here ({exc}). Nothing was changed.")

    # ------------------------------------------------------------ mouse
    def pick(self, x, y):
        got = click_model(self.viewer, self.get_models(), x, y)
        if got is None:
            return
        model, point = got
        d = np.array(self.viewer.ren.GetActiveCamera().GetDirectionOfProjection())
        out = -np.linalg.inv(model.matrix[:3, :3]) @ d
        if self.copy_btn.isChecked():
            self.copy_from(model, point, out)
        elif self.place_btn.isChecked():
            self.place_on(model, point, out)

    # ------------------------------------------------------------ actions
    def copy_from(self, model, point, out):
        try:
            h = self._busy(lambda: find_hole(model.mesh, point))
            if h is None:
                raise PlatformError("No round hole found here. Click on its wall or edge")
            if h.axis @ out < 0:
                h = Hole(h.centre, -h.axis, h.radius)
            radius, depth = self._busy(lambda: measure_platform(model.mesh, h))
        except Exception as exc:  # noqa: BLE001 - nothing was changed
            self._failed("copy", exc)
            return
        self._source, self._target, self.platform = (model.mesh, h, model.matrix.copy()), None, None
        self._set(self.size, 2 * radius)
        self._set(self.depth, depth)
        self._copy()

    def _copy(self):
        if self._source is None:
            return
        mesh, h, _M = self._source
        try:
            self.platform = self._busy(lambda: copy_platform(mesh, h, self.size.value() / 2, self.depth.value()))
            self._say(f"Copied: Ø {self.size.value():.2f} mm. The blue part is the copy; change its diameter or depth "
                      "if it is too small or too large, then press 2."
                      + ("" if self.platform.channel is not None else " The hole is closed at its lower end."))
        except Exception as exc:  # noqa: BLE001
            self.platform = None
            self._failed("copy", exc)
        self._draw()

    def place_on(self, model, point, out):
        _mesh, h, M = self._source
        A, B = M[:3, :3], model.matrix[:3, :3]
        try:
            if abs(np.linalg.det(A) - np.linalg.det(B)) > 1e-3 * abs(np.linalg.det(A)):
                raise PlatformError("The two models have different scales")
            F0 = frame(h.axis) @ A.T @ np.linalg.inv(B.T)
            seat = self._busy(lambda: seat_platform(self.platform, model.mesh, point, out, F0))
        except Exception as exc:  # noqa: BLE001
            self._target = None
            self._failed("place", exc)
            self._draw()
            return
        self._target = (model, model.mesh, seat)
        self._set(self.lift, 0.0)
        self._set(self.turn, 0.0)
        text = f"Placed: {100 * seat.match:.0f}% of the copy lies on the old seat, {seat.error:.3f} mm apart on average. "
        self._say(text + ("Press 3 to replace." if seat.match > 0.4 else
                          "That is little: check the green copy before you replace, and correct height or turn."))
        self._draw()

    def apply(self):
        if self._target is None:
            return
        model = self._target[0]
        try:
            new, info = self._busy(lambda: replace_platform(model.mesh, self.platform, self._seat()))
        except Exception as exc:  # noqa: BLE001
            self._failed("replace", exc)
            return
        self.push_undo(model)
        model.set_mesh(new)
        self._target = None
        self.on_change()
        self._draw()
        self._say("The seat was replaced. Click the next one, or press Analyze to check the model."
                  + (" Some triangles cross beside it; use Repair all." if info["crossing"] else ""))
