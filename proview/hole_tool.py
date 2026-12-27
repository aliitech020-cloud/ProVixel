"""'Perfect hole' box: click the wall or edge of a round hole, see the new cylinder, press Apply."""
from __future__ import annotations

import traceback

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from .angle_tool import tube
from .diagnostics import log
from .mesh import transform_points
from .perfect_hole import Hole, HoleError, find_hole, has_floor, make_perfect, smallest_clean_radius
from .selection import display_ray, pick_mesh


def click_model(viewer, models, x, y):
    """(model, point in its own coordinates) under the mouse, or None."""
    best = None
    for m in models:
        if m.visible:
            hit = pick_mesh(viewer.ren, x, y, m.world_geometry()[0], m.mesh.faces)
            if hit is not None and (best is None or hit[0] < best[1][0]):
                best = (m, hit)
    if best is None:
        return None
    m, hit = best
    return m, (np.linalg.inv(m.matrix) @ np.append(hit[1], 1.0))[:3]


class _Picker:
    """Click: choose the hole. Shift + drag: move the cylinder sideways. Else the camera turns."""

    def __init__(self, box):
        self.box = box
        self._press = None
        self._drag = None

    def on_press(self, x, y, ctrl, shift, repeat):
        if shift and self.box.hole is not None:
            self._drag = (self.box.on_plane(x, y), self.box.hole.centre.copy())
            return True
        self._press = (x, y)
        return False

    def on_move(self, x, y, ctrl, shift):
        if self._drag is None:
            return False
        start, centre = self._drag
        now = self.box.on_plane(x, y)
        if start is not None and now is not None:
            self.box.move_to(centre + now - start)
        return True

    def on_release(self, x, y, ctrl, shift):
        if self._drag is not None:
            self._drag = None
            return True
        p, self._press = self._press, None
        if p is not None and abs(p[0] - x) + abs(p[1] - y) < 4:  # a click, not a turn of the view
            self.box.pick(x, y)
        return False

    def on_wheel(self, direction):
        return False


class HoleBox(QGroupBox):
    def __init__(self, viewer, get_models, push_undo, on_change, status, on_start=lambda: None, parent=None):
        super().__init__("Perfect hole", parent)
        self.viewer = viewer
        self.get_models = get_models
        self.push_undo = push_undo
        self.on_change = on_change
        self.status = status
        self.on_start = on_start
        self.picker = _Picker(self)
        self.model = self.hole = self._mesh = self._click = None
        self._actor = None
        lay = QVBoxLayout(self)
        self.pick_btn = QPushButton("Pick a hole")
        self.pick_btn.setCheckable(True)
        self.pick_btn.setToolTip("Then click the wall or the edge of a round hole (screw channel, implant hole)")
        self.pick_btn.toggled.connect(lambda on: self._toggle(on))
        lay.addWidget(self.pick_btn)
        row = QHBoxLayout()
        row.addWidget(QLabel("Diameter"))
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.4, 14.0)
        self.diameter.setSingleStep(0.05)
        self.diameter.setDecimals(2)
        self.diameter.setSuffix(" mm")
        self.diameter.valueChanged.connect(lambda v: self._set_diameter(v))
        row.addWidget(self.diameter, 1)
        lay.addLayout(row)
        self.through = QCheckBox("Cut right through")
        self.through.setToolTip("On: open to the other side. Off: a hole with a floor keeps its floor")
        lay.addWidget(self.through)
        grid = QGridLayout()
        self.buttons = [self.through]
        for i, (text, fn, tip) in enumerate([
            ("Smallest clean size", self.fit, "The smallest diameter that removes all of the damaged wall"),
            ("Axis from view", self.axis_from_view, "If the cylinder leans: look straight down the hole, then press"),
        ]):
            b = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, f=fn: f())
            grid.addWidget(b, 0, i)
            self.buttons.append(b)
        lay.addLayout(grid)
        b = QPushButton("Apply: new cylinder wall")
        b.setProperty("primary", True)
        b.setToolTip("Removes the old wall and builds an exact cylinder with square edges (Ctrl+Z undoes it)")
        b.clicked.connect(lambda _=False: self.apply())
        lay.addWidget(b)
        self.buttons.append(b)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color:#8c929c; font-size:11px;")
        lay.addWidget(self.info)
        self.clear()

    # ------------------------------------------------------------ state
    def _toggle(self, on):
        if on:
            self.on_start()
            self.viewer.style.tool = self.picker
        else:
            if self.viewer.style.tool is self.picker:
                self.viewer.style.tool = None
            self.clear()
        self.viewer.render()

    def stop(self):
        self.pick_btn.setChecked(False)

    def clear(self, text="Click the wall or edge of a hole. Shift + drag moves the cylinder sideways."):
        self.model = self.hole = self._mesh = self._click = None
        self.info.setText(text)
        self._show()

    def refresh(self):
        """The model may have been changed, moved or removed by something else."""
        if self.hole is None:
            return
        if self.model not in self.get_models() or self.model.mesh is not self._mesh:
            self.clear()
        else:
            self._show()

    def _show(self):
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        from .base_planes import _polydata

        if self._actor is not None:
            self.viewer.ren.RemoveActor(self._actor)
            self._actor = None
        on = self.hole is not None
        for w in self.buttons + [self.diameter]:
            w.setEnabled(on)
        if not on:
            return
        h = self.hole
        self.diameter.blockSignals(True)
        self.diameter.setValue(2 * h.radius)
        self.diameter.blockSignals(False)
        v, f = tube(h.centre - 4 * h.axis, h.centre + 4 * h.axis, h.radius, 72)
        mp = vtkPolyDataMapper()
        mp.SetInputData(_polydata(transform_points(self.model.matrix, v), f))
        a = vtkActor()
        a.SetMapper(mp)
        p = a.GetProperty()
        p.SetColor(0.15, 0.8, 1.0)
        p.SetOpacity(0.45)
        a.PickableOff()
        self.viewer.ren.AddActor(a)
        self._actor = a

    # ------------------------------------------------------------ mouse
    def pick(self, x, y):
        got = click_model(self.viewer, self.get_models(), x, y)
        if got is not None:
            self.choose(*got)

    def on_plane(self, x, y):
        """The mouse on the plane across the axis (model space), None when seen edge-on."""
        inv = np.linalg.inv(self.model.matrix)
        o, d = display_ray(self.viewer.ren, x, y)
        o, d = (inv @ np.append(o, 1.0))[:3], inv[:3, :3] @ d
        a = self.hole.axis
        if abs(d @ a) < 0.2 * np.linalg.norm(d):
            return None
        return o + d * ((self.hole.centre - o) @ a) / (d @ a)

    def move_to(self, centre):
        self.hole.centre = centre
        self._show()
        self.viewer.render()

    # ------------------------------------------------------------ actions
    def _busy(self, fn):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn()
        finally:
            QApplication.restoreOverrideCursor()

    def choose(self, model, click, axis=None):
        found = self._busy(lambda: find_hole(model.mesh, click, axis))
        if found is None:
            text = "No round hole found here. Click on its wall or edge."
            if axis is None:
                self.clear(text)
            self.status(text)
            self.viewer.render()
            return
        self.model, self.hole, self._mesh, self._click = model, found, model.mesh, np.asarray(click)
        self.through.setChecked(not has_floor(model.mesh, found))
        self.fit()

    def fit(self):
        if self.hole is None:
            return
        r = self._busy(lambda: smallest_clean_radius(self._mesh, self.hole, self.through.isChecked()))
        if r is None:
            text = ("The edge around this hole is thin or torn. Check the diameter and the direction; Apply cuts it "
                    "anyway and closes the gaps beside the new wall.")
        else:
            self.hole.radius = r
            text = f"Ø {2 * r:.2f} mm is the smallest size without remains of the old wall."
        self.info.setText(text)
        self._show()
        self.viewer.render()

    def axis_from_view(self):
        if self.hole is None:
            return
        d = np.array(self.viewer.ren.GetActiveCamera().GetDirectionOfProjection())
        d = np.linalg.inv(self.model.matrix[:3, :3]) @ d
        d /= np.linalg.norm(d)
        found = self._busy(lambda: find_hole(self._mesh, self._click, d))
        self.hole = found or Hole(self.hole.centre, d, self.hole.radius)
        self.fit()

    def _set_diameter(self, value):
        if self.hole is not None:
            self.hole.radius = value / 2
            self._show()
            self.viewer.render()

    def apply(self):
        if self.hole is None:
            return
        m, h = self.model, self.hole
        try:
            new, info = self._busy(lambda: make_perfect(m.mesh, h, self.through.isChecked()))
        except HoleError as exc:
            self.info.setText(f"{exc}.")
            self.status(str(exc))
            return
        except Exception as exc:  # noqa: BLE001 - nothing was changed
            log("perfect hole: " + traceback.format_exc())
            self.info.setText(f"The hole could not be cut ({exc}). The model was not changed; try a slightly "
                              "different diameter.")
            return
        self.push_undo(m)
        m.set_mesh(new)
        text = f"New cylinder: Ø {2 * info['radius']:.2f} mm, {info['height']:.1f} mm high"
        if info["gaps"]:
            text += f"; {info['gaps']} gap(s) beside it closed"
        if info["left"]:
            text += "; a large opening next to it was left open"
        self.clear(text)
        self.on_change()
        self.viewer.render()
        self.status(text)
