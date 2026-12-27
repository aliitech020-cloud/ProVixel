"""Pick single triangles in the 3D view and delete, fill, rebuild, flip or smooth them, or move a point."""
from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QGridLayout, QGroupBox, QLabel, QPushButton, QVBoxLayout

from .heal import grow, heal, rebuild
from .mesh import Mesh
from .selection import display_ray, pick_mesh, project

PICK, MOVE = "pick", "move"


# ------------------------------------------------------------------ operations on a mesh
def holes_at(mesh: Mesh, points: np.ndarray, keep_outer_edge: bool = True):
    """Openings whose edge passes through these positions: (loops to fill, outer edges left open)."""
    from scipy.spatial import cKDTree

    from .inspect_mesh import _edges_and_layers
    from .model_builder import boundary_loops

    if not len(points):
        return [], 0
    loops = boundary_loops(mesh.faces)
    outer = _edges_and_layers(mesh, loops)[0] if loops and keep_outer_edge else set()
    tree = cKDTree(points)
    hit = [i for i, lp in enumerate(loops) if (tree.query(mesh.vertices[lp])[0] < 1e-6).any()]
    return [loops[i] for i in hit if i not in outer], sum(i in outer for i in hit)


def flip(mesh: Mesh, sel) -> Mesh:
    f = mesh.faces.copy()
    f[sel] = f[sel][:, ::-1]
    return Mesh(mesh.vertices, f, mesh.colors)


def smooth(mesh: Mesh, sel, rounds: int = 5) -> Mesh:
    """Even out the points of the selected triangles; the edge of an opening stays where it is."""
    f = mesh.faces
    free = np.zeros(mesh.n_vertices, bool)
    free[f[sel].ravel()] = True
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = np.unique(np.sort(e[free[e].any(1)], 1), axis=0, return_counts=True)
    free[e[0][e[1] == 1].ravel()] = False
    a = np.concatenate([e[0][:, 0], e[0][:, 1]])
    b = np.concatenate([e[0][:, 1], e[0][:, 0]])
    use = free[a]
    a, b = a[use], b[use]
    ids = np.flatnonzero(free)
    if not len(ids):
        return mesh
    at = np.searchsorted(ids, a)
    v = mesh.vertices.copy()
    n = np.bincount(at, minlength=len(ids))[:, None]
    for _ in range(rounds):
        s = np.stack([np.bincount(at, v[b, k], minlength=len(ids)) for k in range(3)], 1)
        v[ids] += 0.6 * (s / np.maximum(n, 1) - v[ids])
    return Mesh(v, f, mesh.colors)


# ------------------------------------------------------------------ mouse
class TrianglePicker:
    """Click: add / remove a triangle. Drag over the model: add more (Shift: remove). Beside the model the
    camera turns. In MOVE mode the point next to the mouse is dragged."""

    def __init__(self, viewer, get_models, set_model, push_undo, push_selection_undo, on_change):
        self.viewer = viewer
        self.get_models = get_models
        self.set_model = set_model
        self.push_undo = push_undo
        self.push_selection_undo = push_selection_undo
        self.on_change = on_change
        self.mode = PICK
        self._paint = None
        self._drag = None

    def _hit(self, x, y, models=None):
        """The model under the mouse and what was hit on it: (model, (distance, point, triangle))."""
        best = (None, None)
        for m in models or self.get_models():
            if m.visible:
                hit = pick_mesh(self.viewer.ren, x, y, m.world_geometry()[0], m.mesh.faces)
                if hit is not None and (best[1] is None or hit[0] < best[1][0]):
                    best = (m, hit)
        return best

    def on_press(self, x, y, ctrl, shift, repeat):
        m, hit = self._hit(x, y)
        if hit is None:
            return False
        self.set_model(m)
        if self.mode == MOVE:
            self._start_move(m, hit, x, y)
            return True
        face = int(hit[2])
        self.push_selection_undo(m)
        add = not shift and not m.selection[face]
        self._paint = (m, add, (x, y))
        self._set(m, [face], add)
        return True

    def _set(self, m, faces, add):
        sel = m.selection.copy()
        sel[faces] = add
        m.set_selection(sel)
        self.on_change()
        self.viewer.render()

    def on_move(self, x, y, ctrl, shift):
        if self._drag is not None:
            self._move_to(x, y)
            return True
        if self._paint is None:
            return False
        m, add, start = self._paint
        if abs(x - start[0]) + abs(y - start[1]) < 4:  # a shaky click is still one click
            return True
        _m, hit = self._hit(x, y, [m])
        if hit is not None and m.selection[int(hit[2])] != add:
            self._set(m, [int(hit[2])], add)
        return True

    def on_release(self, x, y, ctrl, shift):
        busy = self._paint is not None or self._drag is not None
        if self._drag is not None:
            self._drag["model"].end_vertex_edit()
            self._drag = None
            self.on_change()
            self.viewer.render()
        self._paint = None
        return busy

    def on_wheel(self, direction):
        return False

    def cancel(self):
        self.on_release(0, 0, False, False)

    # ------------------------------------------------------------ moving a point
    def _start_move(self, m, hit, x, y):
        wv = m.world_geometry()[0]
        tri = m.mesh.faces[int(hit[2])]
        d = project(self.viewer.ren, wv[tri])[:, :2] - [x, y]
        vid = int(tri[np.argmin((d ** 2).sum(1))])
        self.push_undo(m)
        m.begin_vertex_edit()
        f = m.mesh.faces
        ring = np.unique(f[(f == vid).any(1)])
        near = np.zeros(m.mesh.n_vertices, bool)
        near[ring] = True
        self._drag = {"model": m, "vid": vid, "ring": ring, "faces": f[near[f].any(1)], "start": wv[vid].copy(),
                      "from": self._on_plane(x, y, wv[vid]), "inv": np.linalg.inv(m.matrix)}

    def _on_plane(self, x, y, p):
        o, d = display_ray(self.viewer.ren, x, y)
        n = np.array(self.viewer.ren.GetActiveCamera().GetDirectionOfProjection())
        return o + d * ((p - o) @ n) / (d @ n)

    def _move_to(self, x, y):
        s = self._drag
        m, ring, f = s["model"], s["ring"], s["faces"]
        p = s["start"] + self._on_plane(x, y, s["start"]) - s["from"]
        q = s["inv"][:3, :3] @ p + s["inv"][:3, 3]
        v = m.mesh.vertices
        v[s["vid"]] = q
        t = v[f]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        at = np.searchsorted(ring, f)
        ok = ring[np.minimum(at, len(ring) - 1)] == f
        n = np.zeros((len(ring), 3))
        for k in range(3):
            np.add.at(n, at[ok[:, k], k], fn[ok[:, k]])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
        m.set_vertices([s["vid"]], q[None], ring, n)
        self.viewer.render()


# ------------------------------------------------------------------ panel section
class TriangleBox(QGroupBox):
    def __init__(self, viewer, get_models, push_undo, push_selection_undo, on_change, status, keep_edge, parent=None):
        super().__init__("Edit triangles", parent)
        self.viewer = viewer
        self.get_models = get_models
        self._target = None  # the model worked on, when several are chosen
        self.push_undo = push_undo
        self.on_change = on_change
        self.status = status
        self.keep_edge = keep_edge
        self.picker = TrianglePicker(viewer, get_models, self.set_model, push_undo, push_selection_undo, self._changed)
        self._rim = None  # (mesh, edge points of the last deletion)
        self.on_start = lambda: None
        self._edges_of = None
        self.enabled = False  # the Inspect panel is open
        self._outline = None
        lay = QVBoxLayout(self)
        row = QGridLayout()
        self.pick_btn = self._button("Pick triangles", lambda: None,
                                     "Click a triangle to select it, click again to deselect. Drag to add more, "
                                     "Shift removes. Drag beside the model to turn the view.")
        self.move_btn = self._button("Move point", lambda: None, "Drag a corner of a triangle to a new place")
        for b, mode in ((self.pick_btn, PICK), (self.move_btn, MOVE)):
            b.setCheckable(True)
            b.toggled.connect(lambda on, md=mode: self.set_mode(md if on else None, md))
        row.addWidget(self.pick_btn, 0, 0)
        row.addWidget(self.move_btn, 0, 1)
        lay.addLayout(row)
        self.count = QLabel("")
        lay.addWidget(self.count)
        grid = QGridLayout()
        self.need_sel = []
        for i, (text, fn, tip) in enumerate([
            ("Grow", self.grow, "Add the triangles around the selection"),
            ("Clear", self.clear, "Select nothing"),
            ("Delete", self.delete, "Delete the selected triangles (Del)"),
            ("Fill hole", self.fill, "Fill the hole just made by Delete, or the hole next to the selected triangles"),
            ("Delete + fill", self.replace, "Replace the selected triangles by a smooth new surface"),
            ("Smooth", self.smooth, "Even out the selected triangles"),
            ("Flip", self.flip, "Turn the selected triangles the other way round"),
        ]):
            b = self._button(text, fn, tip)
            grid.addWidget(b, i // 2, i % 2)
            if text == "Fill hole":
                self.fill_btn = b
            else:
                self.need_sel.append(b)
        lay.addLayout(grid)
        self.refresh()

    def _button(self, text, fn, tip):
        b = QPushButton(text)
        b.setToolTip(tip)
        b.clicked.connect(lambda _=False: fn())
        return b

    def get_model(self):
        models = self.get_models()
        if self._target in models:
            return self._target
        return models[0] if models else None

    def set_model(self, model):
        old = self.get_model()
        self._target = model
        if old is not model:
            if old is not None and old.selection.any():
                old.clear_selection()
            self.model_changed()

    # ------------------------------------------------------------ mode
    @property
    def active(self):
        return self.viewer.style.tool is self.picker

    def set_mode(self, mode, sender=None):
        other = {PICK: self.move_btn, MOVE: self.pick_btn}.get(mode)
        if other is not None and other.isChecked():
            other.blockSignals(True)
            other.setChecked(False)
            other.blockSignals(False)
        self.picker.cancel()
        if mode is None:
            if self.viewer.style.tool is self.picker:
                self.viewer.style.tool = None
        else:
            self.on_start()
            self.picker.mode = mode
            self.viewer.style.tool = self.picker
        self._show_edges(mode is not None)
        self.refresh()

    def _show_edges(self, on):
        """Outline the triangles of the model while they are being edited."""
        m = self.get_model() if on else None
        if self._edges_of is not None and self._edges_of[0] is not m:
            old, was = self._edges_of
            old.actor.GetProperty().SetEdgeVisibility(was)
            self._edges_of = None
        if m is not None and self._edges_of is None:
            self._edges_of = (m, m.actor.GetProperty().GetEdgeVisibility())
            m.actor.GetProperty().SetEdgeVisibility(True)
        self.viewer.render()

    def set_enabled(self, on):
        self.enabled = on
        if not on:
            self.stop()
        self.refresh()

    def stop(self):
        for b in (self.pick_btn, self.move_btn):
            b.setChecked(False)

    def model_changed(self):
        if self.active:
            self._show_edges(True)
        self.refresh()

    def refresh(self):
        m = self.get_model()
        n = int(m.selection.sum()) if m is not None else 0
        self.count.setText(f"{n:,} triangle(s) selected")
        for b in self.need_sel:
            b.setEnabled(n > 0)
        self.fill_btn.setEnabled(n > 0 or (m is not None and self._rim is not None and self._rim[0] is m.mesh))

        self._draw_outline(m if self.enabled and 0 < n <= 20000 else None)

    def _draw_outline(self, m):
        """The selected triangles, visible also when they lie folded just under the surface."""
        from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

        from .base_planes import _polydata

        if self._outline is not None:
            self.viewer.ren.RemoveActor(self._outline)
            self._outline = None
        if m is None or not m.visible:
            return
        f = m.mesh.faces[m.selection]
        used, inv = np.unique(f, return_inverse=True)
        inv = inv.reshape(-1, 3)
        e = np.unique(np.sort(np.concatenate([inv[:, [0, 1]], inv[:, [1, 2]], inv[:, [2, 0]]]), 1), axis=0)
        M = m.matrix
        mp = vtkPolyDataMapper()
        mp.SetInputData(_polydata(m.mesh.vertices[used] @ M[:3, :3].T + M[:3, 3], lines=e.tolist()))
        mp.SetResolveCoincidentTopologyToPolygonOffset()
        mp.SetRelativeCoincidentTopologyLineOffsetParameters(0, -40000)
        a = vtkActor()
        a.SetMapper(mp)
        a.GetProperty().SetColor(1.0, 0.25, 0.1)
        a.GetProperty().SetLineWidth(2.5)
        a.GetProperty().SetLighting(False)
        a.PickableOff()
        self.viewer.ren.AddActor(a)
        self._outline = a

    def _changed(self):
        self.refresh()
        self.on_change()

    # ------------------------------------------------------------ actions
    def _run(self, fn):
        """fn(mesh, selection) -> (new mesh or None, message)."""
        m = self.get_model()
        if m is None:
            return
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            new, text = fn(m.mesh, m.selection)
            if new is not None:
                self.push_undo(m)
                m.set_mesh(new)
        except Exception as exc:  # noqa: BLE001
            text = f"Not possible here: {exc}"
        finally:
            QApplication.restoreOverrideCursor()
        self._changed()
        self.viewer.render()
        self.status(text)

    def grow(self):
        m = self.get_model()
        if m is not None and m.selection.any():
            self.picker.push_selection_undo(m)
            m.set_selection(grow(m.mesh, m.selection))
            self._changed()
            self.viewer.render()

    def clear(self):
        m = self.get_model()
        if m is not None and m.selection.any():
            self.picker.push_selection_undo(m)
            m.clear_selection()
            self._changed()
            self.viewer.render()

    def delete(self):
        def fn(mesh, sel):
            if not sel.any():
                return None, "Select triangles first"
            if sel.all():
                return None, "This would delete the whole model"
            pts = mesh.vertices[np.unique(mesh.faces[sel])]
            new = mesh.remove_faces(sel)
            self._rim = (new, pts)
            return new, f"{int(sel.sum())} triangle(s) deleted. 'Fill hole' closes the opening."
        self._run(fn)

    def fill(self):
        def fn(mesh, sel):
            from .repair import fill_holes

            if sel.any():
                pts = mesh.vertices[np.unique(mesh.faces[sel])]
            elif self._rim is not None and self._rim[0] is mesh:
                pts = self._rim[1]
            else:
                return None, "Select a triangle at the edge of the hole first"
            loops, outer = holes_at(mesh, pts, self.keep_edge())
            if not loops:
                return None, ("This is the outer edge of the scan; untick 'Keep the scan's outer edge open' to fill it"
                              if outer else "There is no hole next to these triangles")
            new, n, _ = fill_holes(mesh, only=loops)
            return (new, f"{n} hole(s) filled") if n else (None, "This hole could not be filled")
        self._run(fn)

    def replace(self):
        def fn(mesh, sel):
            if not sel.any():
                return None, "Select triangles first"
            if sel.all():
                return None, "This would delete the whole model"
            new, n = rebuild(mesh, sel)
            if not n:
                return None, "The selection touches an open edge; use Delete, then Fill hole"
            return new, f"{int(sel.sum())} triangle(s) replaced by a new surface"
        self._run(fn)

    def smooth(self):
        self._run(lambda mesh, sel: (smooth(mesh, sel), "Smoothed") if sel.any() else (None, "Select triangles first"))

    def flip(self):
        self._run(lambda mesh, sel: (flip(mesh, sel), f"{int(sel.sum())} triangle(s) turned") if sel.any()
                  else (None, "Select triangles first"))


def fix_issue(mesh: Mesh, issue, keep_outer_edge: bool = True) -> tuple[Mesh | None, str]:
    """Repair one problem found by inspect_mesh.analyze."""
    from .fuse import _repair_seam, join_layers
    from .inspect_mesh import _edges_and_layers, orient_consistently
    from .model_builder import boundary_loops
    from .repair import fill_holes

    kind = issue.kind
    if kind == "edge":
        return None, "This is the outer edge of the scan; untick 'Keep the scan's outer edge open' to fill it"
    if kind == "hole":
        new, n, _ = fill_holes(mesh, only=[issue.loop])
        return (new, "Hole filled") if n else (None, "This hole could not be filled")
    if kind == "layers":
        new, n = join_layers(mesh, 1.5)
        return (new, "Layers joined") if n else (None, "The layers could not be joined")
    if kind == "loose":
        return mesh.remove_faces(np.isin(np.arange(mesh.n_faces), issue.faces)), "Loose piece removed"
    if kind == "flipped":
        return orient_consistently(mesh), "Triangles turned"
    if kind == "nonmanifold":
        loops = boundary_loops(mesh.faces)
        outer = _edges_and_layers(mesh, loops)[0] if loops else set()
        keep = mesh.vertices[np.concatenate([loops[i] for i in outer])] if outer else None
        return _repair_seam(mesh, np.array([issue.position]), radius=2.0, max_hole=6.0, keep_pts=keep), "Spot repaired"
    if kind == "degenerate":
        new, n = rebuild(mesh, grow(mesh, np.isin(np.arange(mesh.n_faces), issue.faces)))
        return (new, "Spot rebuilt") if n else (None, "This spot touches an open edge; edit it by hand")
    new, ok = heal(mesh, issue.faces, max_size=15.0)
    return (new, "Spot rebuilt") if ok else (
        None, "This spot could not be rebuilt by itself: select the triangles around it (Grow), then Delete + fill")
