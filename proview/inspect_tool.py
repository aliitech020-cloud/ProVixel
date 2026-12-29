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

from .hole_tool import HoleBox
from .inspect_mesh import KINDS, analyze, repair_all
from .part_tool import PartBox
from .platform_tool import PlatformBox
from .triangle_tool import TriangleBox, fix_issue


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
        length, radius = max(0.02 * diag, 0.8), max(0.0035 * diag, 0.13)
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
    def __init__(self, viewer, get_models, push_undo, on_change, status, push_selection_undo=lambda m: None, parent=None):
        super().__init__(parent)
        self.viewer = viewer
        self.get_models = get_models
        self.push_undo = push_undo
        self.on_change = on_change
        self.status = status
        self.pins = Pins(viewer)
        self.entries = []  # (model, issue)
        self.active = False
        self.analyzed = False  # pins are shown only after Analyze, and only while they fit the model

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
        self.keep_edge.toggled.connect(lambda _on: self.run() if self.analyzed else None)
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
                     "non-manifold spots, fills the holes and rebuilds folded and crossing triangles (Ctrl+Z undoes it)")
        b.clicked.connect(lambda _=False: self.repair())
        bl.addWidget(b)
        self.fix_btn = QPushButton("Fix this one")
        self.fix_btn.setToolTip("Repairs only the problem chosen in the list")
        self.fix_btn.clicked.connect(lambda _=False: self.fix_one())
        self.fix_btn.setEnabled(False)
        bl.insertWidget(bl.count() - 1, self.fix_btn)
        hint = QLabel("Click an item to look at it; its triangles are selected for editing.")
        hint.setStyleSheet("color:#8c929c; font-size:11px;")
        bl.addWidget(hint)
        hint.setWordWrap(True)
        lay.addWidget(box)
        self.tri = TriangleBox(viewer, get_models, push_undo, push_selection_undo, on_change, status,
                               self.keep_edge.isChecked)
        lay.addWidget(self.tri)
        self.holes = HoleBox(viewer, get_models, push_undo, on_change, status, on_start=self._start_hole)
        lay.addWidget(self.holes)
        self.platforms = PlatformBox(viewer, get_models, push_undo, on_change, status, on_start=self._start_platform)
        lay.addWidget(self.platforms)
        self.parts = PartBox(viewer, get_models, push_undo, on_change, status, on_start=self._start_part)
        lay.addWidget(self.parts)
        self.tri.on_start = lambda: (self.holes.stop(), self.platforms.stop(), self.parts.stop())
        lay.addStretch(1)

    def set_active(self, on):
        self.active = on
        self.forget("Press Analyze to look for problems.")
        if on:
            self.tri.set_enabled(True)
        else:
            self.tri.set_enabled(False)
            self.holes.stop()
            self.platforms.stop()
            self.parts.stop()

    def forget(self, text):
        """Drop the results: no pins, empty list."""
        self.analyzed = False
        self.list.clear()
        self.entries, self._mesh_of, self._seen = [], [], []
        self.fix_btn.setEnabled(False)
        self.summary.setText(text)
        self.pins.clear()

    def refresh(self):
        """The model or its selection changed elsewhere (undo, another model chosen)."""
        if self.active:
            if self.analyzed and any(m.mesh is not mesh or m not in self.viewer.models
                                     or not np.array_equal(m.matrix, M) for m, mesh, M in self._seen):
                self.forget("The model was changed. Press Analyze to check it again.")
            self.tri.model_changed()
            self.holes.refresh()
            self.platforms.refresh()
            self.parts.refresh()

    def run(self):
        models = self.get_models()
        self.list.clear()
        self.fix_btn.setEnabled(False)
        self.entries, self._mesh_of = [], []  # _mesh_of: the mesh each problem was found in
        if not models:
            self.summary.setText("Select a model first.")
            self.pins.clear()
            return
        self.analyzed = True
        self._seen = [(m, m.mesh, m.matrix.copy()) for m in models]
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
                    self._mesh_of.append(m.mesh)
                    it = QListWidgetItem(f"●  {iss.label}" + (f"   ({m.name})" if len(models) > 1 else ""))
                    it.setForeground(QColor.fromRgbF(*KINDS[iss.kind][1]))
                    self.list.addItem(it)
        finally:
            QApplication.restoreOverrideCursor()
        self.summary.setText("<br>".join(texts))
        self.pins.show(items, diag)
        self.status(" | ".join(t.replace("<b>", "").replace("</b>", "") for t in texts))

    def focus(self, row):
        ok = 0 <= row < len(self.entries)
        self.fix_btn.setEnabled(ok)
        if not ok:
            return
        m, iss, pos = self.entries[row]
        cam = self.viewer.ren.GetActiveCamera()
        d = np.array(cam.GetPosition()) - np.array(cam.GetFocalPoint())
        dist = np.linalg.norm(d) or 1.0
        new_dist = min(dist, 40.0)
        cam.SetFocalPoint(*pos)
        cam.SetPosition(*(pos + d / dist * new_dist))
        if cam.GetParallelProjection():
            cam.SetParallelScale(min(cam.GetParallelScale(), 3.0 if iss.kind in ("folded", "intersect", "degenerate")
                                     else 11.0))
        if iss.faces is not None and m.mesh is self._mesh_of[row]:
            self.tri.set_model(m)
            sel = np.zeros(m.mesh.n_faces, bool)
            sel[iss.faces] = True
            m.set_selection(sel)
            self.tri.refresh()
            self.on_change()
        else:
            m.clear_selection()
            self.tri.refresh()
        self.viewer.render()

    def _start_hole(self):
        self.tri.stop()
        self.platforms.stop()
        self.parts.stop()
        self.pins.clear()  # they would hide the hole

    def _start_platform(self):
        self.tri.stop()
        self.holes.stop()
        self.parts.stop()
        self.pins.clear()

    def _start_part(self):
        self.tri.stop()
        self.holes.stop()
        self.platforms.stop()
        self.pins.clear()

    def fix_one(self):
        row = self.list.currentRow()
        if not (0 <= row < len(self.entries)):
            return
        m, iss, _pos = self.entries[row]
        if m.mesh is not self._mesh_of[row]:
            self.status("The model was changed; analyzed again - choose the problem once more")
            self.run()
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            new, text = fix_issue(m.mesh, iss, self.keep_edge.isChecked())
        except Exception as exc:  # noqa: BLE001
            new, text = None, f"Not possible here: {exc}"
        finally:
            QApplication.restoreOverrideCursor()
        if new is not None:
            self.push_undo(m)
            m.set_mesh(new)
            self.on_change()
            self.run()
            self.list.setCurrentRow(min(row, self.list.count() - 1))
        self.status(text)

    def repair(self):
        analyzed = self.analyzed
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
        again = analyzed
        self.on_change()
        if again:
            self.run()
        else:
            self.summary.setText("Repaired. Press Analyze to check the model.")
            self.status("Repaired")
