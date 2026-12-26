"""Angle tool: reads the axis of the scan bodies (no library, no company), draws them as cylinders,
and draws a second cylinder on each along the direction you look from, with the angle between the two."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .implant_fit import _perp_basis
from .implant_tool import Overlay, _Picker
from .scan_axis import find_axis

AXIS_COLOR = (0.3, 0.9, 0.45)
VIEW_COLOR = (1.0, 0.6, 0.15)
LENGTH = 25.0  # mm, above the centre
BELOW = 8.0  # mm, the first cylinder also goes down


def unit(d):
    d = np.asarray(d, float)
    return d / (np.linalg.norm(d) or 1.0)


def towards(axis, d):
    """``d`` as a unit vector on the same side as ``axis`` (a line has no sign)."""
    d = unit(d)
    return -d if d @ axis < 0 else d


def angle_between(axis, d) -> float:
    """Degrees between two lines (0-90)."""
    return float(np.degrees(np.arccos(np.clip(abs(unit(axis) @ unit(d)), 0.0, 1.0))))


def with_angle(axis, d, degrees):
    """Direction leaning from ``axis`` to the same side as ``d``, by exactly ``degrees``."""
    axis = unit(axis)
    side = towards(axis, d)
    side = side - (side @ axis) * axis
    side = unit(side) if np.linalg.norm(side) > 1e-6 else _perp_basis(axis)[0]
    a = np.radians(degrees)
    return np.cos(a) * axis + np.sin(a) * side


def tube(start, end, radius, n=40):
    """Closed cylinder surface between two points: (vertices, faces)."""
    t, u = _perp_basis(unit(end - start))
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = radius * (np.outer(np.cos(ang), t) + np.outer(np.sin(ang), u))
    V = np.vstack([start + ring, end + ring, [start], [end]])
    i = np.arange(n)
    j = (i + 1) % n
    F = np.vstack([np.column_stack([i, j, i + n]), np.column_stack([j, j + n, i + n]),
                   np.column_stack([np.full(n, 2 * n), j, i]), np.column_stack([np.full(n, 2 * n + 1), i + n, j + n])])
    return V, F


class Site:
    """A scan body's axis, kept relative to its model so that it follows the model when it moves."""

    def __init__(self, model, centre, axis, diameter):
        self.model = model
        self.diameter = diameter
        self._centre = np.linalg.inv(model.matrix) @ np.append(centre, 1.0)
        self._view = None
        self.hole = self.post = None
        self.basis = []
        self.set_axis(axis)

    def set_axis(self, axis):
        self._axis = self.model.matrix[:3, :3].T @ unit(axis)

    @property
    def centre(self):
        return (self.model.matrix @ self._centre)[:3]

    @property
    def axis(self):
        return unit(self.model.matrix[:3, :3] @ self._axis)

    @property
    def view(self):
        return None if self._view is None else unit(self.model.matrix[:3, :3] @ self._view)

    @view.setter
    def view(self, d):
        self._view = None if d is None else self.model.matrix[:3, :3].T @ towards(self.axis, d)

    @property
    def angle(self):
        return None if self._view is None else angle_between(self.axis, self.view)


def read_scan_body(model, point, look):
    """The axis of the scan body under a clicked point (world), or None. ``look``: towards the viewer."""
    found = find_axis(model.world_geometry()[0], model.mesh.faces, point, look)
    if found is None:
        return None
    site = Site(model, found.centre, found.axis, 2 * (found.post or found.hole))
    site.hole, site.post, site.sigma, site.basis = found.hole, found.post, found.sigma, found.basis
    return site


class AnglePanel(QWidget):
    def __init__(self, viewer, status, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.status = status
        self.overlay = Overlay(viewer)
        self.picker = _Picker(self)
        self.sites = []
        self.common = None  # the direction looked from (world), the same for every scan body
        self.active = False

        lay = QVBoxLayout(self)
        box = QGroupBox("1. Scan bodies")
        bl = QVBoxLayout(box)
        self.btn_pick = QPushButton("Click the scan bodies")
        self.btn_pick.setCheckable(True)
        self.btn_pick.setProperty("primary", True)
        self.btn_pick.toggled.connect(lambda on: self._pick_mode(on))
        bl.addWidget(self.btn_pick)
        self.info = QLabel("Click on each scan body, anywhere on it.")
        self.info.setWordWrap(True)
        bl.addWidget(self.info)
        self.list = QListWidget()
        self.list.setMaximumHeight(190)
        self.list.currentRowChanged.connect(lambda _r: self.refresh())
        bl.addWidget(self.list)
        row = QHBoxLayout()
        b = QPushButton("Flip axis")
        b.setToolTip("If the cylinder points into the jaw instead of out of it")
        b.clicked.connect(lambda _=False: self.flip())
        row.addWidget(b)
        b = QPushButton("Axis from view")
        b.setToolTip("If the green cylinder is not right: look straight down the scan body's hole, then press - the "
                     "selected cylinder takes that direction")
        b.clicked.connect(lambda _=False: self.axis_from_view())
        row.addWidget(b)
        b = QPushButton("Remove")
        b.clicked.connect(lambda _=False: self.remove())
        row.addWidget(b)
        bl.addLayout(row)
        lay.addWidget(box)

        box = QGroupBox("2. Angle")
        bl = QVBoxLayout(box)
        self.live = QLabel("")
        self.live.setWordWrap(True)
        self.live.setToolTip("Angle between each scan body and the direction you look from now")
        bl.addWidget(self.live)
        self.btn_view = QPushButton("Look from view")
        self.btn_view.setProperty("primary", True)
        self.btn_view.setToolTip("Turn the model until you look from the direction you want, then press: a second "
                                 "cylinder along your view is drawn on every scan body, with its angle")
        self.btn_view.clicked.connect(lambda _=False: self.from_view())
        bl.addWidget(self.btn_view)
        self.result = QLabel("")
        self.result.setAlignment(Qt.AlignCenter)
        self.result.setStyleSheet("font-size:22px; font-weight:600; color:#ff9a26;")
        bl.addWidget(self.result)
        form = QFormLayout()
        self.angle = QDoubleSpinBox()
        self.angle.setRange(0.0, 90.0)
        self.angle.setDecimals(1)
        self.angle.setSuffix("°")
        self.angle.setKeyboardTracking(False)
        self.angle.setToolTip("Selected scan body only: its second cylinder keeps its side and leans by this much")
        self.angle.valueChanged.connect(lambda a: self.set_angle(a))
        form.addRow("Exact angle (selected)", self.angle)
        self.diameter = QDoubleSpinBox()
        self.diameter.setRange(0.5, 6.0)
        self.diameter.setSingleStep(0.1)
        self.diameter.setValue(2.0)
        self.diameter.setSuffix(" mm")
        self.diameter.valueChanged.connect(lambda _d: self.refresh())
        form.addRow("Cylinder Ø", self.diameter)
        bl.addLayout(form)
        b = QPushButton("Look along the scan body")
        b.setToolTip("Turn the view so that you look straight down the scan body (0°)")
        b.clicked.connect(lambda _=False: self.look_along(self.site.axis if self.site else None))
        bl.addWidget(b)
        self.btn_look2 = QPushButton("Look along the second cylinder")
        self.btn_look2.clicked.connect(lambda _=False: self.look_along(self.site.view if self.site else None))
        bl.addWidget(self.btn_look2)
        lay.addWidget(box)
        hint = QLabel("Green: the scan bodies' directions. Orange: the direction you looked from (the same for all).")
        hint.setWordWrap(True)
        hint.setStyleSheet("color:#8c929c; font-size:11px;")
        lay.addWidget(hint)
        lay.addStretch(1)

        self.timer = QTimer(self)  # live angle while the model is turned
        self.timer.setInterval(120)
        self.timer.timeout.connect(lambda: self._tick())
        self.refresh()

    # ------------------------------------------------------------------ state
    @property
    def site(self):
        r = self.list.currentRow()
        return self.sites[r] if 0 <= r < len(self.sites) else None

    def set_active(self, on):
        self.active = on
        if on:
            self.refresh()
            self.timer.start()
            if not self.sites:
                self.btn_pick.setChecked(True)
        else:
            self.timer.stop()
            self.btn_pick.setChecked(False)
            self.overlay.clear()

    def _pick_mode(self, on):
        if on:
            self.viewer.style.tool = self.picker
            self.status("Click on each scan body. Press the button again when done")
        elif self.viewer.style.tool is self.picker:
            self.viewer.style.tool = None

    def _look(self):
        """Unit vector towards the viewer: one direction for all scan bodies."""
        cam = self.viewer.ren.GetActiveCamera()
        return unit(np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint()))

    def _tick(self):
        if any(s.model not in self.viewer.models for s in self.sites):  # a model was removed
            self._fill()
            return
        d = self._look()
        text = "   ".join(f"{i + 1}: {angle_between(s.axis, d):.1f}°" for i, s in enumerate(self.sites))
        text = text and f"Your view now:   {text}"
        if text != self.live.text():
            self.live.setText(text)

    def _fill(self, row=None):
        row = self.list.currentRow() if row is None else row
        self.sites = [s for s in self.sites if s.model in self.viewer.models]
        self.list.blockSignals(True)
        self.list.clear()
        for i, _s in enumerate(self.sites):
            self.list.addItem(f"Scan body {i + 1}")
        self.list.setCurrentRow(min(row, len(self.sites) - 1))
        self.list.blockSignals(False)
        self.refresh()

    # ------------------------------------------------------------------ actions
    def clicked(self, model, point):
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            site = read_scan_body(model, point, self._look())
        finally:
            QApplication.restoreOverrideCursor()
        if site is None:
            self.info.setText("No scan body found there. Click on the scan body itself (its top or its side).")
            self.status(self.info.text())
            return  # picking stays on: click again
        if self.common is not None:
            site.view = self.common
        near = [i for i, s in enumerate(self.sites)
                if s.model is model and np.linalg.norm(s.centre - site.centre) < 3.0]
        if near:  # the same scan body again: replace it
            self.sites[near[0]] = site
        else:
            self.sites.append(site)
        self._fill(near[0] if near else len(self.sites) - 1)
        self.status(f"{len(self.sites)} scan body(ies) read. Click the next one, or turn the model and press "
                    "Look from view")

    def from_view(self):
        if not self.sites:
            self.status("Click a scan body first")
            return
        self.btn_pick.setChecked(False)
        self.common = self._look()
        for s in self.sites:
            s.view = self.common
        self.refresh()

    def axis_from_view(self):
        s = self.site
        if s is not None:
            view = s.view
            s.set_axis(self._look())
            s.basis = ["view"]
            s.view = view
            self.refresh()

    def set_angle(self, degrees):
        s = self.site
        if s is None:
            return
        s.view = with_angle(s.axis, self._look() if s.view is None else s.view, degrees)
        self.refresh()

    def flip(self):
        s = self.site
        if s is not None:
            view = s.view
            s.set_axis(-s.axis)
            s.view = view  # to the same side again
            self.refresh()

    def remove(self):
        if self.site is not None:
            del self.sites[self.list.currentRow()]
            self._fill()

    def look_along(self, d):
        s = self.site
        if s is None or d is None:
            return
        cam = self.viewer.ren.GetActiveCamera()
        dist = np.linalg.norm(np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint()))
        up = np.array(cam.GetViewUp())
        if np.linalg.norm(np.cross(up, d)) < 0.1:
            up = _perp_basis(d)[0]
        cam.SetFocalPoint(*s.centre)
        cam.SetPosition(*(s.centre + d * dist))
        cam.SetViewUp(*up)
        cam.OrthogonalizeViewUp()
        self.viewer.render()

    # ------------------------------------------------------------------ display
    def refresh(self):
        s = self.site
        ang = None if s is None else s.angle
        self.btn_view.setEnabled(s is not None)
        self.angle.setEnabled(s is not None)
        self.btn_look2.setEnabled(ang is not None)
        angles = [(x.angle, i + 1) for i, x in enumerate(self.sites) if x.angle is not None]
        if len(angles) > 1:
            self.result.setText(f"Largest {max(angles)[0]:.1f}°  (no. {max(angles)[1]})")
        else:
            self.result.setText(f"{angles[0][0]:.1f}°" if angles else "")
        self.angle.blockSignals(True)
        self.angle.setValue(ang or 0.0)
        self.angle.blockSignals(False)
        if s is not None:
            names = {"hole": "screw hole", "post": "round post", "top": "flat top", "view": "your view"}
            text = f"No. {self.list.currentRow() + 1}: axis from the " + ", ".join(names[k] for k in s.basis)
            if len(s.basis) == 1 and s.basis != ["view"]:
                text += ". Little of it was scanned: check that the green cylinder runs along the scan body."
            self.info.setText(text)
        for i, x in enumerate(self.sites):
            it = self.list.item(i)
            if it is not None:
                it.setText(f"Scan body {i + 1}" + ("" if x.angle is None else f"      {x.angle:.1f}°"))
        if self.active:
            self._draw()

    def _draw(self):
        from .base_planes import _polydata

        ov = self.overlay
        ov.clear()
        r = self.diameter.value() / 2
        many = len(self.sites) > 1
        for i, x in enumerate(self.sites):
            c, a, d = x.centre, x.axis, x.view
            name = f"{i + 1}:  " if many else ""
            ov._add(_polydata(*tube(c - a * BELOW, c + a * LENGTH, r)), AXIS_COLOR, 0.8)
            if d is None:
                if many:
                    self._label(c + 1.08 * LENGTH * a, str(i + 1), x is self.site)
                continue
            ov._add(_polydata(*tube(c, c + d * LENGTH, r)), VIEW_COLOR, 0.8)
            self._label(c + 1.12 * LENGTH * unit(a + d), f"{name}{x.angle:.1f}°", x is self.site)
            if x.angle < 0.5:
                continue
            t = np.radians(np.linspace(0, x.angle, 32))
            side = unit(d - (d @ a) * a)
            arc = c + 0.85 * LENGTH * (np.outer(np.cos(t), a) + np.outer(np.sin(t), side))
            ov._add(_polydata(arc, lines=[list(range(len(arc)))]), (1.0, 1.0, 1.0), width=3)
        self.viewer.render()

    def _label(self, pos, text, selected=False):
        from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D

        t = vtkBillboardTextActor3D()
        t.SetPosition(*pos)
        t.SetInput(text)
        p = t.GetTextProperty()
        p.SetFontSize(24)
        p.SetBold(True)
        p.SetColor(*((1.0, 0.85, 0.3) if selected and len(self.sites) > 1 else (1.0, 1.0, 1.0)))
        p.SetJustificationToCentered()
        t.PickableOff()
        self.viewer.ren.AddActor(t)
        self.overlay.actors.append(t)
