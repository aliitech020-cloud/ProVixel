"""Crash logging and a self-test used by CI on Windows.

The windowed exe has no console, so errors would otherwise vanish. Everything
goes to %LOCALAPPDATA%\\ProVixel\\proview.log (or ~/.proview/proview.log).
"""
from __future__ import annotations

import datetime
import faulthandler
import os
import platform
import sys
import traceback

_log_file = None


def log_path() -> str:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(os.path.expanduser("~"), ".proview")
    folder = os.path.join(base, "ProVixel")
    os.makedirs(folder, exist_ok=True)
    return os.path.join(folder, "proview.log")


def log(msg: str) -> None:
    if _log_file is not None:
        _log_file.write(f"[{datetime.datetime.now():%H:%M:%S}] {msg}\n")
        _log_file.flush()


def setup() -> None:
    """Start the log, catch Python exceptions and native crashes."""
    global _log_file
    try:
        _log_file = open(log_path(), "w", encoding="utf-8", buffering=1)
    except OSError:
        return
    from . import __version__

    log(f"ProVixel {__version__} | Python {sys.version.split()[0]} | {platform.platform()} | "
        f"frozen={getattr(sys, 'frozen', False)}")
    faulthandler.enable(_log_file)  # native crashes (e.g. in the OpenGL driver)

    # windowed exe: stdout/stderr are None, give them somewhere to go
    if sys.stdout is None:
        sys.stdout = _log_file
    if sys.stderr is None:
        sys.stderr = _log_file

    def hook(exc_type, exc, tb):
        text = "".join(traceback.format_exception(exc_type, exc, tb))
        log("UNHANDLED EXCEPTION\n" + text)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox

            if QApplication.instance() is not None:
                QMessageBox.critical(None, "ProVixel error",
                                     f"{exc_type.__name__}: {exc}\n\nDetails were saved to:\n{log_path()}")
        except Exception:  # noqa: BLE001
            pass

    sys.excepthook = hook


def route_vtk_messages() -> None:
    """Send VTK warnings to the log instead of VTK's pop-up window on Windows."""
    try:
        from vtkmodules.vtkCommonCore import vtkFileOutputWindow, vtkOutputWindow

        win = vtkFileOutputWindow()
        win.SetFileName(log_path() + ".vtk.txt")
        vtkOutputWindow.SetInstance(win)
    except Exception as exc:  # noqa: BLE001
        log(f"could not redirect VTK output: {exc}")


def project_center(viewer, model):
    """Display position of the model's centre (a point that is on the model for the test shapes)."""
    import numpy as np

    from .selection import project

    lo, hi = model.world_bounds()
    return project(viewer.ren, ((lo + hi) / 2)[None])[0, :2]


def _selftest_implant(win, app, root):
    import os

    import numpy as np

    from .mesh import Mesh, merge_meshes, save_stl
    from .model import Model

    def body(R, flat, top, bottom, nt=64, nz=40):
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        rings = []
        for z in np.linspace(bottom, top, nz):
            x, y = R * np.cos(th), R * np.sin(th)
            if flat is not None and z > top - 4:
                x = np.minimum(x, flat)
            rings.append(np.column_stack([x, y, np.full(nt, z)]))
        V = np.vstack(rings + [[[0, 0, bottom]], [[0, 0, top]]])
        F = []
        for k in range(nz - 1):
            for i in range(nt):
                a, b = k * nt + i, k * nt + (i + 1) % nt
                F += [(a, b, a + nt), (b, b + nt, a + nt)]
        for i in range(nt):
            F += [(nz * nt, (i + 1) % nt, i), (nz * nt + 1, (nz - 1) * nt + i, (nz - 1) * nt + (i + 1) % nt)]
        return Mesh(V, np.array(F))

    lib = os.path.join(root, "Test")
    os.makedirs(lib)
    sb = body(2.0, 1.3, 10.0, -1.0)
    save_stl(os.path.join(lib, "sb.stl"), sb)
    save_stl(os.path.join(lib, "analog.stl"), body(2.0, None, 0.0, -12.0))
    with open(os.path.join(lib, "config.xml"), "w", encoding="utf-8") as fh:
        fh.write("<ImplantLibraryEntry><AxisOcclusal><x>0</x><y>0</y><z>1</z></AxisOcclusal>"
                 "<MarkerFilename>sb.stl</MarkerFilename><DisplayInformation>Test</DisplayInformation>"
                 "<TypeConfig><ImplantTypeConfig><ImplantFilename>analog.stl</ImplantFilename>"
                 "<DisplayInformation>Test implant</DisplayInformation></ImplantTypeConfig></TypeConfig>"
                 "</ImplantLibraryEntry>")
    part = sb.keep_faces((sb.vertices[sb.faces][:, :, 2] > 3).all(1))
    g = np.linspace(-8, 8, 41)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()])
    P = P[np.hypot(*P.T) > 2.3]
    from scipy.spatial import Delaunay

    t = Delaunay(P).simplices
    t = t[np.hypot(*P[t].mean(1).T) > 2.3]
    gum = Mesh(np.column_stack([P, np.full(len(P), 3.0)]), t)
    scan = merge_meshes([part, gum])
    win.settings.setValue("implant/library", root)
    win._add_model(Model("implant scan", scan))
    m = win.viewer.models[-1]
    win.model_list.setCurrentRow(len(win.viewer.models) - 1)
    win.a_implant.setChecked(True)
    ip = win.implant_panel
    ip.occlusal_override = np.array([0.0, 0.0, 1.0])
    ip.clicked(m, np.array([-2.0, 0.0, 8.0]), wait=True)
    assert ip.matches and ip.matches[0].score > 0.6, "implant: scan body not identified"
    assert "Straight" in ip.result_lbl.text(), "implant: unexpected suggestion"
    win.a_implant.setChecked(False)
    # the angle tool on the same scan body
    win.a_angle.setChecked(True)
    ap = win.angle_panel
    ap.clicked(m, np.array([-2.0, 0.0, 8.0]))
    assert ap.site is not None and ap.site.axis[2] > 0.999, "angle: scan body axis not found"
    ap.look_along(np.array([np.sin(np.radians(20)), 0.0, np.cos(np.radians(20))]))
    ap.from_view()
    assert abs(ap.site.angle - 20) < 0.5, f"angle: {ap.site.angle}"
    # in the parallel view the second cylinder is seen exactly end-on
    from .selection import project

    assert win.viewer.ren.GetActiveCamera().GetParallelProjection(), "the parallel view is not on"
    ends = project(win.viewer.ren, np.array([ap.site.centre, ap.site.centre + 25 * ap.site.view]))[:, :2]
    assert np.linalg.norm(ends[0] - ends[1]) < 1.0, f"angle: not end-on {ends}"
    ap.angle.setValue(15.0)
    assert abs(ap.site.angle - 15) < 0.1 and ap.site.view[0] > 0.2, "angle: exact angle"
    assert ap.overlay.actors
    win.a_angle.setChecked(False)
    assert not ap.overlay.actors


def _selftest_hole(win):
    """Click the ragged wall of a hole, apply the perfect cylinder, undo."""
    import numpy as np

    from .mesh import Mesh
    from .model import Model
    from .selection import project

    n, R = 72, 1.4
    rng = np.random.default_rng(2)
    a = np.arange(n) * 2 * np.pi / n
    prof = [(7, -2), (3, -2), (R, -2)] + [(R, z) for z in np.linspace(-1.6, 1.6, 9)] + [(R, 2), (3, 2), (7, 2)]
    V = []
    for k, (r, z) in enumerate(prof):
        r = r + (rng.uniform(-0.1, 0.1, n) if 2 < k < 12 else 0)
        V.append(np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, float(z))]))
    m, i = len(prof), np.arange(n)
    F = []
    for k in range(m):
        p, q, j = k * n, (k + 1) % m * n, (i + 1) % n
        F += [np.column_stack([p + i, q + i, p + j]), np.column_stack([p + j, q + i, q + j])]
    mesh = Mesh(np.vstack(V), np.vstack(F))
    if mesh.face_normals()[mesh.face_centroids()[:, 2] > 1.99][:, 2].mean() < 0:
        mesh = Mesh(mesh.vertices, mesh.faces[:, ::-1])
    win._add_model(Model("hole test", mesh))
    model = win.viewer.models[-1]
    win.model_list.clearSelection()
    win.model_list.item(len(win.viewer.models) - 1).setSelected(True)
    for mm in win.viewer.models:
        mm.actor.SetVisibility(mm is model)
    hb = win.inspect_panel.holes
    hb.pick_btn.setChecked(True)
    ren = win.viewer.ren
    mid = model.world_geometry()[0].mean(0)
    cam = ren.GetActiveCamera()
    cam.SetFocalPoint(*mid)
    cam.SetPosition(*(mid + model.matrix[:3, :3] @ np.array([30.0, 0, 60.0])))
    cam.SetParallelScale(6)
    win.viewer.render()
    wall = (model.matrix @ np.array([-R, 0, 1.2, 1.0]))[:3]
    x, y = project(ren, wall[None])[0, :2]
    hb.picker.on_press(x, y, False, False, 0)
    hb.picker.on_release(x, y, False, False)
    assert hb.hole is not None, "hole: not found"
    assert abs(hb.hole.axis[2]) > 0.999 and 1.4 < hb.hole.radius < 1.65, f"hole: {hb.hole}"
    r, o, axis = hb.hole.radius, hb.hole.centre.copy(), hb.hole.axis.copy()
    hb.apply()
    q = model.mesh.vertices - o
    d = np.linalg.norm(q - np.outer(q @ axis, axis), axis=1)
    assert model.mesh is not mesh and abs(d.min() - r) < 0.01 and (np.abs(d - r) < 0.01).sum() > 140, f"hole: wall not round: {hb.info.text()}"
    win.undo()
    assert model.mesh is mesh
    hb.stop()
    for mm in win.viewer.models:
        mm.actor.SetVisibility(True)


def _selftest_triangles(win, model):
    """Pick a triangle with the mouse, delete it, fill the hole, move a point, undo; then a folded triangle."""
    import numpy as np

    from .mesh import Mesh
    from .selection import project

    tb = win.inspect_panel.tri
    win.model_list.clearSelection()
    win.model_list.item(win.viewer.models.index(model)).setSelected(True)
    for m in win.viewer.models:
        m.actor.SetVisibility(m is model)
    ren = win.viewer.ren
    cam = ren.GetActiveCamera()
    wv, cen, nrm = model.world_geometry()
    mid = wv.mean(0)
    cam.SetFocalPoint(*mid)
    cam.SetPosition(*(mid - np.array([0, 80.0, 0])))
    cam.SetViewUp(0, 0, 1)
    cam.SetParallelScale(12)
    win.viewer.render()
    face = int(np.argmin(np.linalg.norm(cen - (mid - [0, 8.0, 0]), axis=1)))
    x, y = project(ren, cen[face][None])[0, :2]
    n0, steps = model.mesh.n_faces, len(win.undo_stack)
    model.clear_selection()
    tb.pick_btn.setChecked(True)
    assert tb.active and model.actor.GetProperty().GetEdgeVisibility()
    tb.picker.on_press(x, y, False, False, 0)
    tb.picker.on_release(x, y, False, False)
    assert model.selection.sum() == 1 and model.selection[face], "triangles: wrong triangle picked"
    tb.grow()
    k = int(model.selection.sum())
    assert k > 3
    tb.delete()
    assert model.mesh.n_faces == n0 - k and tb.fill_btn.isEnabled()
    tb.fill()
    win.inspect_panel.run()
    assert not [1 for mm, _i, _p in win.inspect_panel.entries if mm is model], "triangles: hole not filled"
    tb.move_btn.setChecked(True)
    assert not tb.pick_btn.isChecked()
    before = model.mesh.vertices.copy()
    tb.picker.on_press(x, y, False, False, 0)
    tb.picker.on_move(x + 15, y, False, False)
    tb.picker.on_release(x + 15, y, False, False)
    assert (model.mesh.vertices != before).any(1).sum() == 1, "triangles: point not moved"
    while len(win.undo_stack) > steps:
        win.undo()
    assert model.mesh.n_faces == n0, "triangles: undo"
    tb.move_btn.setChecked(False)
    assert tb._outline is None or model.selection.any()
    assert not tb.active and not model.actor.GetProperty().GetEdgeVisibility()
    # a point pulled across its neighbours: folded triangles, found although the model is closed
    v = model.mesh.vertices.copy()
    a = int(model.mesh.faces[face][0])
    ring = np.unique(model.mesh.faces[(model.mesh.faces == a).any(1)])
    far = ring[np.argmax(np.linalg.norm(v[ring] - v[a], axis=1))]
    v[a] += 1.6 * (v[far] - v[a])
    model.set_mesh(Mesh(v, model.mesh.faces))
    ip = win.inspect_panel
    ip.run()
    row = next((r for r, (mm, i, _p) in enumerate(ip.entries) if mm is model and i.kind in ("folded", "intersect")), -1)
    assert row >= 0, "inspect: folded triangles not found"
    ip.list.setCurrentRow(row)
    assert model.selection.any(), "inspect: the problem's triangles are not selected"
    ip.fix_one()
    left = [i.label for mm, i, _p in ip.entries if mm is model]
    assert not left, f"inspect: still {left} after 'Fix this one'"
    for m in win.viewer.models:
        m.actor.SetVisibility(True)


def _selftest_inspect(win):
    import numpy as np

    from .mesh import Mesh
    from .model import Model

    rng = np.random.default_rng(1)
    pts = rng.normal(size=(800, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 8
    from scipy.spatial import ConvexHull

    f = ConvexHull(pts).simplices.copy()
    m = Mesh(pts, f)
    out = np.einsum("ij,ij->i", m.face_normals(), m.face_centroids()) < 0
    f[out] = f[out][:, ::-1]
    c = Mesh(pts, f).face_centroids()
    f = f[np.linalg.norm(c - [8, 0, 0], axis=1) > 2.0]  # one hole
    win._add_model(Model("inspect test", Mesh(pts, f)))
    model = win.viewer.models[-1]
    win.model_list.setCurrentRow(len(win.viewer.models) - 1)
    win.a_inspect.setChecked(True)
    ip = win.inspect_panel
    assert not ip.pins.actors and not ip.entries, "inspect: pins before Analyze"
    ip.run()
    assert any(iss.kind == "hole" for mm, iss, _p in ip.entries if mm is model), "inspect: hole not found"
    assert ip.pins.actors, "inspect: no pins"
    ip.list.setCurrentRow(0)
    ip.repair()
    left = [iss.label for mm, iss, _p in ip.entries if mm is model]
    assert not left, f"inspect: still {left} after repair"
    _selftest_triangles(win, model)
    _selftest_hole(win)
    _selftest_platform(win)
    _selftest_part(win)
    win.a_inspect.setChecked(False)
    assert not ip.pins.actors and ip.tri._outline is None


def _selftest_platform(win):
    """Copy the seat of one body, place it on a second one, replace, undo."""
    import numpy as np

    from .mesh import Mesh
    from .model import Model
    from .selection import project

    def body(at, rough):
        n = 72
        a = np.arange(n) * 2 * np.pi / n
        prof = [(2.2, 0), (1.95, 0), (1.7, 0), (1.6, -0.3), (1.4, -0.95), (1.2, -1.6), (1.2, -2), (1.2, -3), (1.2, -4),
                (5.5, -4), (6, -3), (4.5, -1.5), (3, -0.6)]
        rng = np.random.default_rng(1)
        V = []
        for k, (r, z) in enumerate(prof):
            b = rng.normal(0, rough, (n, 2)) if 1 <= k <= 4 else np.zeros((n, 2))
            V.append(np.column_stack([(r + b[:, 0]) * np.cos(a), (r + b[:, 0]) * np.sin(a), z + b[:, 1]]))
        m, i, F = len(prof), np.arange(n), []
        j = (i + 1) % n
        for k in range(m):
            p, q = k * n, (k + 1) % m * n
            F += [np.column_stack([p + i, p + j, q + i]), np.column_stack([p + j, q + j, q + i])]
        return Mesh(np.vstack(V) + at, np.vstack(F))

    models = []
    for name, at, rough in (("good seat", [0, 0, 0], 0.0), ("bad seat", [16.0, 2, 1], 0.05)):
        win._add_model(Model(name, body(np.array(at, float), rough)))
        models.append(win.viewer.models[-1])
    win.model_list.clearSelection()
    k = len(win.viewer.models)
    for row in (k - 2, k - 1):
        win.model_list.item(row).setSelected(True)
    for mm in win.viewer.models:
        mm.actor.SetVisibility(mm in models)
    pb = win.inspect_panel.platforms
    ren = win.viewer.ren
    cam = ren.GetActiveCamera()

    def click(model, at):
        mid = (model.matrix @ np.append(np.array(at, float) + [0, 0, -1], 1))[:3]
        cam.SetFocalPoint(*mid)
        cam.SetPosition(*(mid + model.matrix[:3, :3] @ np.array([15.0, 0, 60.0])))
        cam.SetParallelScale(6)
        win.viewer.render()
        x, y = project(ren, (model.matrix @ np.append(np.array(at) + [-1.4, 0, -0.95], 1))[None, :3])[0, :2]
        pb.picker.on_press(x, y, False, False, 0)
        pb.picker.on_release(x, y, False, False)

    pb.copy_btn.setChecked(True)
    click(models[0], [0, 0, 0])
    assert pb.platform is not None and pb._actor is not None, pb.info.text()
    assert 4.0 < pb.size.value() < 5.6, pb.size.value()
    pb.place_btn.setChecked(True)
    assert not pb.copy_btn.isChecked() and win.viewer.style.tool is pb.picker
    click(models[1], [16.0, 2, 1])
    assert pb._target is not None and pb._target[0] is models[1], pb.info.text()
    old = models[1].mesh
    pb.apply()
    assert models[1].mesh is not old, pb.info.text()
    q = models[1].mesh.vertices - [16.0, 2, 1]
    r = np.linalg.norm(q[:, :2], axis=1)
    top = q[(r > 1.75) & (r < 2.1) & (q[:, 2] > -0.5), 2]
    assert len(top) and np.abs(top).max() < 0.05, f"platform: height {np.abs(top).max()}"
    win.undo()
    assert models[1].mesh.n_faces == old.n_faces
    pb.stop()
    assert win.viewer.style.tool is None and pb._actor is None
    log("selftest: platform ok")


def _selftest_part(win):
    """Copy a scan body, place it on the remains of a second one, replace, undo."""
    import numpy as np

    from .mesh import Mesh
    from .model import Model
    from .selection import project

    def body(at):
        n = 90
        a = np.arange(n) * 2 * np.pi / n
        wall = np.min([d / np.maximum(np.cos(a - np.radians(t)), 0.15)
                       for t, d in ((0, 2.6), (62, 2.2), (118, 2.3), (180, 1.5), (241, 2.35), (300, 2.1))], 0)
        V = []
        for s, z in [(max(k / 8, 0.01), 0.0) for k in range(9)] + [(1.0, -h) for h in np.arange(0.3, 5.1, 0.3)]:
            x = s * wall * np.cos(a)
            V.append(np.column_stack([x, s * wall * np.sin(a), z - 0.9 * np.clip(x - 0.4, 0, None) * (1 + z / 5)]))
        for r in np.arange(0.4, 6, 0.4):
            V.append(np.column_stack([(wall + r) * np.cos(a), (wall + r) * np.sin(a), np.full(n, -5 - 0.15 * r)]))
        i, F = np.arange(n), []
        j = (i + 1) % n
        for k in range(len(V) - 1):
            p, q = k * n, (k + 1) * n
            F += [np.column_stack([p + i, q + i, p + j]), np.column_stack([p + j, q + i, q + j])]
        return Mesh(np.vstack(V) + at, np.vstack(F))

    at = np.array([16.0, 2, 1])
    bad = body(at)
    c = bad.face_centroids() - at
    bad = bad.remove_faces((np.linalg.norm(c - [2, 1, -1], axis=1) < 1.8) | (np.linalg.norm(c - [0, -2, -3], axis=1) < 1.3))
    models = []
    for name, mesh in (("good body", body(np.zeros(3))), ("bad body", bad)):
        win._add_model(Model(name, mesh))
        models.append(win.viewer.models[-1])
    win.model_list.clearSelection()
    k = len(win.viewer.models)
    for row in (k - 2, k - 1):
        win.model_list.item(row).setSelected(True)
    for mm in win.viewer.models:
        mm.actor.SetVisibility(mm in models)
    pb = win.inspect_panel.parts
    ren = win.viewer.ren
    cam = ren.GetActiveCamera()

    def click(model, o):
        mid = (model.matrix @ np.append(o + [0, 0, -2], 1))[:3]
        cam.SetFocalPoint(*mid)
        cam.SetPosition(*(mid + model.matrix[:3, :3] @ np.array([-35.0, 0, 50.0])))
        cam.SetParallelScale(8)
        win.viewer.render()
        x, y = project(ren, (model.matrix @ np.append(o + [-1.5, 0, -2], 1))[None, :3])[0, :2]
        pb.picker.on_press(x, y, False, False, 0)
        pb.picker.on_release(x, y, False, False)

    pb.copy_btn.setChecked(True)
    click(models[0], np.zeros(3))
    assert pb.platform is not None and 3.5 < pb.depth.value() < 5.6, pb.info.text()
    pb.place_btn.setChecked(True)
    click(models[1], at)
    assert pb._target is not None and pb._target[2].covered > 0.8, pb.info.text()
    F, centre = pb._source_pose()
    seat = pb._seat()
    err = np.abs(pb.platform.v @ seat.F + seat.centre - (pb.platform.v @ F + centre + at)).max()
    assert err < 0.05, f"part: {err} mm off"
    pb.fit_again()
    old = models[1].mesh
    pb.apply()
    assert models[1].mesh is not old and "was replaced." in pb.info.text(), pb.info.text()
    win.undo()
    assert models[1].mesh.n_faces == old.n_faces
    pb.stop()
    assert win.viewer.style.tool is None and pb._actor is None
    for mm in win.viewer.models:
        mm.actor.SetVisibility(True)
    log("selftest: part ok")


def run_selftest(win, app, out_png: str) -> None:
    """Exercise the main features, save a screenshot and quit (exit code 0 = ok)."""
    import numpy as np

    from .mesh import Mesh
    from .model import Model

    try:
        log("selftest: start")
        u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60, endpoint=False), np.linspace(0.1, np.pi - 0.1, 40))
        r = 10 + 2 * np.sin(3 * u) * np.sin(v)
        pts = np.stack([r * np.cos(u) * np.sin(v), r * np.sin(u) * np.sin(v), r * np.cos(v)], -1).reshape(-1, 3)
        faces = []
        for i in range(39):
            for j in range(60):
                a, b = i * 60 + j, i * 60 + (j + 1) % 60
                faces += [(a, a + 60, b), (b, a + 60, b + 60)]
        colors = (np.abs(pts) * 20).clip(0, 255).astype(np.uint8)
        win._add_model(Model("selftest", Mesh(pts, np.array(faces), colors)))
        win._add_model(Model("selftest2", Mesh(pts + 25, np.array(faces))))
        log("selftest: models added")
        win.viewer.models[1].set_opacity(0.5)
        for name in ("front", "top", "iso"):
            win.viewer.set_view(name, animate=False)
        win.viewer.cube.hover(0, 0)
        log("selftest: views ok")
        win.open_repair("cut")
        win.cut._prepare(win.viewer.models[0])
        win.a_repair.setChecked(False)
        log("selftest: cut prepare ok")
        win.a_section.setChecked(True)
        w, h = win.viewer.rw.GetSize()
        win.section.tool.on_press(int(w * 0.2), h // 2, False, False, 0)
        win.section.tool.on_move(w // 2, h // 2, False, False)
        win.section.tool.on_release(int(w * 0.8), h // 2, False, False)
        assert win.section.curves, "section produced no curves"
        win.section_panel.refresh_view()
        win.a_section.setChecked(False)
        log("selftest: section ok")
        win.panel.row_widget(0)._set_material("Zirconia - Glossy")
        win.panel.row_widget(1)._set_material("Stone - Blue")
        win.a_flat.setChecked(True)
        win.a_flat.setChecked(False)
        win.model_list.setCurrentRow(0)
        win.a_orient.setChecked(True)
        win.orient.rotate_step(2, 15)
        win.orient.drop_to_plane()
        win.orient.cancel()
        win.a_orient.setChecked(False)
        log("selftest: flat + orientation ok")
        # model builder on an open surface (the first model has an open edge at the poles)
        import numpy as _np

        from .model_builder import BuildOptions, build_model

        g = _np.linspace(-10, 10, 41)
        X, Y = _np.meshgrid(g, g, indexing="ij")
        Z = 6 + 2 * _np.cos(X / 3) * _np.cos(Y / 3) - 0.04 * (X ** 2 + Y ** 2)  # open edge low, like a scan
        sv = _np.stack([X, Y, Z], -1).reshape(-1, 3)
        sf = []
        for i in range(40):
            for j in range(40):
                q = i * 41 + j
                sf += [(q, q + 41, q + 1), (q + 1, q + 41, q + 42)]
        built = build_model(Mesh(sv, _np.array(sf)), BuildOptions(voxel=0.4))
        upper = build_model(Mesh(sv * [1, 1, -1], _np.array(sf)[:, ::-1]), BuildOptions(voxel=0.4))
        assert upper.n_faces > 0
        from .repair import fill_holes

        holed = Mesh(sv, _np.array(sf)).remove_faces(_np.arange(len(sf)) % 997 == 5)
        fill_holes(holed, 5.0)
        assert built.n_faces > 0
        log("selftest: model builder ok")
        m0 = win.viewer.models[0]
        win.model_list.setCurrentRow(0)
        win.open_repair("cut")
        cpt = project_center(win.viewer, m0)
        win.cut.select_island(m0, cpt[0], cpt[1])
        win.cut.clear()
        for tool, shift in (("build", False), ("build", True), ("smooth", False), ("smooth", True)):
            win.open_repair(tool)
            win.sculpt.on_move(cpt[0], cpt[1], False, shift)
            if win.sculpt.on_press(cpt[0], cpt[1], False, shift, 0):
                win.sculpt.on_move(cpt[0] + 4, cpt[1] + 3, False, shift)
                win.sculpt.on_release(cpt[0] + 4, cpt[1] + 3, False, shift)
        win.sculpt.on_wheel_mod(1, False, True)
        win.sculpt.on_wheel_mod(1, True, False)
        win.undo()
        win.a_repair.setChecked(False)
        log("selftest: island select + sculpt ok")
        # model builder panel: set from view, live preview, text label
        import time as _time

        from PySide6.QtWidgets import QMessageBox as _QMB

        def _fail(*args, **_kw):
            raise AssertionError(str(args[2]) if len(args) > 2 else "message box")

        _orig_warning = _QMB.warning
        _QMB.warning = staticmethod(_fail)
        try:
            win.model_list.setCurrentRow(0)
            win.a_builder.setChecked(True)
            bp = win.builder_panel
            bp.set_from_view()
            assert bp.options().up is not None
            bp.auto.setChecked(True)
            assert bp.options().up is None
            bp.live.setChecked(True)
            bp.update_preview()
            t0 = _time.time()
            while bp.model_preview.running and _time.time() - t0 < 120:
                app.processEvents()
                _time.sleep(0.05)
            app.processEvents()
            log(f"selftest: live preview shown={bp.model_preview.shown}")
            bp.live.setChecked(False)  # back to the scan itself for the text
            from .builder_tool import TextPlacer

            bp.text.setText("PV 1,2")
            bp.text_size.setValue(2.0)
            placer = TextPlacer(bp)
            hit = placer._frame_at(*project_center(win.viewer, win.viewer.models[0]))
            assert hit is not None, "text: no surface under the centre"
            n_before = hit[3].mesh.n_faces
            bp.place_text(*hit)
            assert hit[3].mesh.n_faces != n_before, "text was not added"
            win.undo()
            win.a_builder.setChecked(False)
        finally:
            _QMB.warning = _orig_warning
        log("selftest: builder preview + text ok")
        win.a_survey.setChecked(True)
        win.survey.set_from_view()
        win.survey.tilt("x", 5)
        assert win.survey.stats is not None
        win.a_survey.setChecked(False)
        log("selftest: survey ok")
        win.model_list.selectAll()
        win.merge_models(fuse=False)
        win.model_list.selectAll()
        win.merge_models(fuse=True, gap=1.0)
        from PySide6.QtCore import QEvent, QPointF, Qt, QTimer
        from PySide6.QtGui import QMouseEvent
        from PySide6.QtWidgets import QApplication, QDialog, QInputDialog, QLineEdit

        def type_name():
            dlg = QApplication.activeModalWidget()
            dlg.findChild(QLineEdit, "mergeName").setText("  Ali  upper/1 ")
            dlg.accept()

        kept = [win.settings.value(k) for k in ("merge_fuse", "fuse_gap")]
        win.settings.setValue("merge_fuse", "false")
        win.model_list.selectAll()
        QTimer.singleShot(0, type_name)
        win.merge_models()
        for k, old in zip(("merge_fuse", "fuse_gap"), kept):
            win.settings.setValue(k, old) if old is not None else win.settings.remove(k)
        named = win.viewer.models[-1]
        assert named.name == "Ali upper/1", named.name

        def rename():
            dlg = QApplication.activeModalWidget()
            assert isinstance(dlg, QInputDialog)
            dlg.setTextValue("bridge 14-16")
            dlg.done(QDialog.Accepted)

        row = win.model_list.itemWidget(win.model_list.item(win.model_list.count() - 1))
        QTimer.singleShot(0, rename)
        at = QPointF(row.name.geometry().center())
        QApplication.sendEvent(row.name, QMouseEvent(QEvent.MouseButtonDblClick, QPointF(3, 3), row.mapToGlobal(at),
                                                     Qt.LeftButton, Qt.LeftButton, Qt.NoModifier))
        assert named.name == "bridge 14-16" and "bridge" in row.name.text(), named.name
        log("selftest: merge ok")
        # cases: save the scene as a case, change something, reopen, restore the first step
        import tempfile

        from .cases import Case, CaseInfo

        root = tempfile.mkdtemp(prefix="provixel_cases_")
        n_models = len(win.viewer.models)
        assert win.new_case(CaseInfo("Selftest Patient", "Dr. Test", case_no="1", teeth="36"), from_scene=True,
                            root=root)
        path = win.case.path
        m0 = win.viewer.models[0]
        win.push_undo(m0)
        m0.set_mesh(m0.mesh.remove_faces(np.arange(m0.mesh.n_faces) < 10))
        win._case_flush(force=True)
        assert len(win.case.steps) == 2, win.case.steps
        win.close_case()
        assert not win.viewer.models
        assert win.open_case(path)
        assert len(win.viewer.models) == n_models
        assert win.viewer.models[0].mesh.n_faces == m0.mesh.n_faces
        win.case_history(restore=1)
        assert len(Case.load(path).steps) == 3
        win.close_case()
        log("selftest: cases ok")
        # implant: a small library with one scan body, a scan of it, identify + suggest
        _selftest_implant(win, app, tempfile.mkdtemp(prefix="provixel_lib_"))
        log("selftest: implant ok")
        _selftest_inspect(win)
        log("selftest: inspect ok")
        win.viewer.screenshot(out_png)
        log("selftest: PASSED")
        app.exit(0)
    except Exception:  # noqa: BLE001
        log("selftest: FAILED\n" + traceback.format_exc())
        app.exit(1)
