"""Inspect panel: marks the problems of a model with pins (like a mesh inspector) and repairs them."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QGroupBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .inspect_mesh import KINDS, analyze, repair_all


class Pins:
    """Pins (a line out of the surface with a ball on its tip) and outlines of open edges."""

    def __init__(self, viewer):
        self.viewer = viewer
        self.actors = []

    def clear(self):
        for a in self.actors:
            self.viewer.ren.RemoveActor(a)
        self.actors = []
        self.viewer.render()

    def _actor(self, pd, color, width=None, lines=False):
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        mp = vtkPolyDataMapper()
        mp.SetInputData(pd)
        if lines:
            mp.SetResolveCoincidentTopologyToPolygonOffset()
            mp.SetRelativeCoincidentTopologyLineOffsetParameters(-3, -3)
        a = vtkActor()
        a.SetMapper(mp)
        p = a.GetProperty()
        p.SetColor(*color)
        if width:
            p.SetLineWidth(width)
            p.SetLighting(False)
        a.PickableOff()
        self.viewer.ren.AddActor(a)
        self.actors.append(a)

    def show(self, items, diag):
        """items: (kind, world position, world normal, world loop points or None)."""
        from vtkmodules.util.numpy_support import vtk_to_numpy
        from vtkmodules.vtkFiltersSources import vtkSphereSource

        from .base_planes import _polydata

        self.clear()
        length, radius = 0.06 * diag, 0.012 * diag
        sp = vtkSphereSource()
        sp.SetThetaResolution(14)
        sp.SetPhiResolution(10)
        sp.SetRadius(radius)
        sp.Update()
        sv = vtk_to_numpy(sp.GetOutput().GetPoints().GetData()).astype(float)
        sf = vtk_to_numpy(sp.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3)
        by_kind = {}
        for kind, pos, nrm, loop in items:
            by_kind.setdefault(kind, []).append((pos, nrm, loop))
        for kind, lst in by_kind.items():
            color = KINDS[kind][1]
            tips = np.array([p + n * length for p, n, _ in lst])
            starts = np.array([p for p, _, _ in lst])
            pts = np.vstack([starts, tips])
            k = len(lst)
            self._actor(_polydata(pts, lines=[[i, i + k] for i in range(k)]), color, width=2, lines=True)
            balls_v = (sv[None, :, :] + tips[:, None, :]).reshape(-1, 3)
            balls_f = (sf[None, :, :] + (np.arange(k) * len(sv))[:, None, None]).reshape(-1, 3)
            self._actor(_polydata(balls_v, balls_f), color)
            outlines = [loop for _, _, loop in lst if loop is not None and len(loop) > 2]
            if outlines:
                pts_l, cells, off = [], [], 0
                for lp in outlines:
                    pts_l.append(lp)
                    cells.append(list(range(off, off + len(lp))) + [off])
                    off += len(lp)
                self._actor(_polydata(np.vstack(pts_l), lines=cells), color, width=3, lines=True)
        self.viewer.render()


class InspectPanel(QWidget):
    def __init__(self, viewer, get_models, push_undo, on_change, status, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.get_models = get_models
        self.push_undo = push_undo
        self.on_change = on_change
        self.status = status
        self.pins = Pins(viewer)
        self.entries = []  # (model, issue)
        self.active = False

        lay = QVBoxLayout(self)
        box = QGroupBox("Inspect")
        bl = QVBoxLayout(box)
        b = QPushButton("Analyze")
        b.setProperty("primary", True)
        b.clicked.connect(lambda _=False: self.run())
        bl.addWidget(b)
        self.keep_edge = QCheckBox("Keep the scan's outer edge open")
        self.keep_edge.setChecked(True)
        self.keep_edge.setToolTip("An open scan's outer edge is shown in blue and is not filled by Repair all")
        self.keep_edge.toggled.connect(lambda _on: self.run() if self.active else None)
        bl.addWidget(self.keep_edge)
        self.summary = QLabel("")
        self.summary.setWordWrap(True)
        bl.addWidget(self.summary)
        legend = QLabel("  ".join(f"<span style='color:{QColor.fromRgbF(*c).name()}'>●</span> {name}"
                                  for name, c in KINDS.values()))
        legend.setWordWrap(True)
        legend.setStyleSheet("font-size:11px;")
        bl.addWidget(legend)
        self.list = QListWidget()
        self.list.setMinimumHeight(160)
        self.list.currentRowChanged.connect(lambda r: self.focus(r))
        bl.addWidget(self.list)
        b = QPushButton("Repair all")
        b.setToolTip("Removes degenerate and repeated triangles and loose pieces, turns flipped triangles, fixes "
                     "non-manifold spots and fills the holes (Ctrl+Z undoes it)")
        b.clicked.connect(lambda _=False: self.repair())
        bl.addWidget(b)
        hint = QLabel("Click an item to look at it.")
        hint.setStyleSheet("color:#8c929c; font-size:11px;")
        bl.addWidget(hint)
        lay.addWidget(box)
        lay.addStretch(1)

    def set_active(self, on):
        self.active = on
        if on:
            self.run()
        else:
            self.pins.clear()

    def run(self):
        models = self.get_models()
        self.list.clear()
        self.entries = []
        if not models:
            self.summary.setText("Select a model first.")
            self.pins.clear()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        items, texts, diag = [], [], 1.0
        try:
            for m in models:
                rep = analyze(m.mesh, self.keep_edge.isChecked())
                M = m.matrix
                wv = m.mesh.vertices @ M[:3, :3].T + M[:3, 3]
                diag = max(diag, float(np.linalg.norm(wv.max(0) - wv.min(0))))
                texts.append((f"<b>{m.name}</b>: " if len(models) > 1 else "") + rep.summary)
                for iss in rep.issues:
                    pos = M[:3, :3] @ iss.position + M[:3, 3]
                    nrm = M[:3, :3] @ iss.normal
                    nrm = nrm / (np.linalg.norm(nrm) or 1.0)
                    loop = wv[iss.loop] if iss.loop is not None else None
                    items.append((iss.kind, pos, nrm, loop))
                    self.entries.append((m, iss, pos))
                    it = QListWidgetItem(f"●  {iss.label}" + (f"   ({m.name})" if len(models) > 1 else ""))
                    it.setForeground(QColor.fromRgbF(*KINDS[iss.kind][1]))
                    self.list.addItem(it)
        finally:
            QApplication.restoreOverrideCursor()
        self.summary.setText("<br>".join(texts))
        self.pins.show(items, diag)
        self.status(" | ".join(t.replace("<b>", "").replace("</b>", "") for t in texts))

    def focus(self, row):
        if not (0 <= row < len(self.entries)):
            return
        _m, iss, pos = self.entries[row]
        cam = self.viewer.ren.GetActiveCamera()
        d = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        dist = np.linalg.norm(d) or 1.0
        new_dist = min(dist, 40.0)
        cam.SetFocalPoint(*pos)
        cam.SetPosition(*(pos + d / dist * new_dist))
        if cam.GetParallelProjection():
            cam.SetParallelScale(min(cam.GetParallelScale(), 11.0))
        self.viewer.render()

    def repair(self):
        models = self.get_models()
        if not models:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            for m in models:
                fixed = repair_all(m.mesh, self.keep_edge.isChecked(),
                                   progress=lambda t: (self.status(t), QApplication.processEvents()))
                self.push_undo(m)
                m.set_mesh(fixed)
        finally:
            QApplication.restoreOverrideCursor()
        self.on_change()
        self.run()
