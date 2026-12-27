import os
import tempfile

import numpy as np
import pytest

from proview.alignment import FixedTarget, auto_align, best_fit, kabsch, make_matrix
from proview.mesh import Mesh, load_stl, save_stl, transform_points
from proview.selection import points_in_polygon, segment_distance


def bumpy_mesh(nu=60, nv=40):
    """An asymmetric closed-ish blob (no rotational symmetry)."""
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
    v = np.linspace(0.05, np.pi - 0.05, nv)
    U, V = np.meshgrid(u, v)
    r = 10 + 2.0 * np.sin(3 * U) * np.sin(V) + 1.5 * np.cos(2 * V) + 0.8 * np.cos(U)
    x = r * np.cos(U) * np.sin(V) * 1.4
    y = r * np.sin(U) * np.sin(V)
    z = r * np.cos(V) * 0.7
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    faces = []
    for i in range(nv - 1):
        for j in range(nu):
            a = i * nu + j
            b = i * nu + (j + 1) % nu
            c = (i + 1) * nu + j
            d = (i + 1) * nu + (j + 1) % nu
            faces += [(a, c, b), (b, c, d)]
    return Mesh(verts, np.array(faces))


def random_rigid(seed, angle=0.6, shift=5.0):
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K
    return make_matrix(R, rng.normal(size=3) * shift)


def test_stl_roundtrip():
    m = bumpy_mesh()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "نموذج.stl")  # non-ASCII path
        save_stl(p, m)
        m2 = load_stl(p)
    assert m2.n_faces == m.n_faces
    assert m2.n_vertices == m.n_vertices
    assert np.allclose(np.sort(m2.vertices, axis=0), np.sort(m.vertices.astype(np.float32), axis=0), atol=1e-5)


def test_ascii_stl():
    txt = """solid t
facet normal 0 0 1
 outer loop
  vertex 0 0 0
  vertex 1 0 0
  vertex 0 1 0
 endloop
endfacet
facet normal 0 0 1
 outer loop
  vertex 1 0 0
  vertex 1 1 0
  vertex 0 1 0
 endloop
endfacet
endsolid t
"""
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.stl")
        with open(p, "w") as fh:
            fh.write(txt)
        m = load_stl(p)
    assert m.n_faces == 2 and m.n_vertices == 4


def test_remove_faces_and_components():
    m = bumpy_mesh()
    mask = np.zeros(m.n_faces, bool)
    mask[:100] = True
    m2 = m.remove_faces(mask)
    assert m2.n_faces == m.n_faces - 100
    assert m2.faces.max() < m2.n_vertices
    # two separate copies -> two components
    from proview.mesh import merge_meshes

    shifted = Mesh(m.vertices + 100, m.faces)
    count, labels = merge_meshes([m, shifted]).connected_components()
    assert count == 2


def test_kabsch():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(10, 3))
    T = random_rigid(1)
    Q = transform_points(T, P)
    assert np.allclose(kabsch(P, Q), T, atol=1e-9)


def test_best_fit_and_auto_align():
    m = bumpy_mesh()
    target = FixedTarget(m.vertices, m.vertex_normals())
    # small misalignment: best fit
    T = random_rigid(2, angle=0.15, shift=1.0)
    moved = transform_points(T, m.vertices)
    moved_n = m.vertex_normals(moved)
    res = best_fit(moved, moved_n, target)
    assert np.allclose(transform_points(res.matrix, moved), m.vertices, atol=1e-3)
    # large misalignment: auto align
    T = random_rigid(3, angle=2.5, shift=20.0)
    moved = transform_points(T, m.vertices)
    moved_n = m.vertex_normals(moved)
    res = auto_align(moved, moved_n, target)
    assert res.inlier_fraction > 0.99
    assert np.allclose(transform_points(res.matrix, moved), m.vertices, atol=1e-2)


def test_selection_helpers():
    poly = np.array([[0, 0], [10, 0], [10, 10], [0, 10]], float)
    pts = np.array([[5, 5], [11, 5], [-1, -1], [9.9, 0.1]])
    assert points_in_polygon(pts, poly).tolist() == [True, False, False, True]
    d = segment_distance(np.array([[0, 1], [5, 3], [12, 0]], float), np.array([0, 0.0]), np.array([10, 0.0]))
    assert np.allclose(d, [1, 3, 2])


def test_ply_roundtrip_and_formats():
    from proview.mesh import load_mesh, save_mesh

    m = bumpy_mesh()
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.ply")
        save_mesh(p, m)
        m2 = load_mesh(p)
        assert m2.n_faces == m.n_faces and np.allclose(m2.vertices, m.vertices, atol=1e-4)
        # ascii with a quad, extra vertex props and a big-endian binary with colors
        with open(os.path.join(d, "q.ply"), "w") as fh:
            fh.write("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\n"
                     "property float z\nproperty uchar red\nelement face 1\n"
                     "property list uchar int vertex_indices\nend_header\n"
                     "0 0 0 255\n1 0 0 255\n1 1 0 255\n0 1 0 255\n4 0 1 2 3\n")
        q = load_mesh(os.path.join(d, "q.ply"))
        assert q.n_faces == 2 and q.n_vertices == 4
        vdt = np.dtype([("x", ">f4"), ("y", ">f4"), ("z", ">f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")])
        v = np.zeros(m.n_vertices, vdt)
        v["x"], v["y"], v["z"] = m.vertices.T
        fdt = np.dtype([("n", "u1"), ("i", ">i4", (3,))])
        f = np.zeros(m.n_faces, fdt)
        f["n"], f["i"] = 3, m.faces
        with open(os.path.join(d, "b.ply"), "wb") as fh:
            fh.write((f"ply\nformat binary_big_endian 1.0\nelement vertex {m.n_vertices}\nproperty float x\n"
                      "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
                      f"property uchar blue\nelement face {m.n_faces}\nproperty list uchar int vertex_indices\n"
                      "end_header\n").encode())
            fh.write(v.tobytes() + f.tobytes())
        v["red"], v["green"], v["blue"] = 10, 200, 30
        with open(os.path.join(d, "b.ply"), "r+b") as fh:
            fh.seek(-(len(v.tobytes()) + len(f.tobytes())), 2)
            fh.write(v.tobytes())
        b = load_mesh(os.path.join(d, "b.ply"))
        assert b.n_faces == m.n_faces and np.allclose(b.vertices, m.vertices, atol=1e-4)
        assert b.colors is not None and (b.colors == [10, 200, 30]).all()
        # colors survive cutting, merging and saving
        cut = b.remove_faces(np.arange(b.n_faces) < 50)
        assert len(cut.colors) == cut.n_vertices
        from proview.mesh import merge_meshes
        mm = merge_meshes([cut, m], [(1, 1, 1), (1, 0, 0)])
        assert mm.colors.shape == (mm.n_vertices, 3) and (mm.colors[-1] == [255, 0, 0]).all()
        save_mesh(os.path.join(d, "c.ply"), mm)
        assert (load_mesh(os.path.join(d, "c.ply")).colors == mm.colors).all()


def test_plane_section_and_gap():
    from proview.section import gap_analysis, plane_basis, plane_section, to_plane_2d

    m = bumpy_mesh(120, 80)
    segs = plane_section(m.vertices, m.faces, [0, 0, 0], [0, 1, 0])
    assert len(segs) > 50
    assert np.allclose(segs[..., 1], 0, atol=1e-9)  # all on the plane y = 0
    # the section of a closed surface is closed: every end point is shared by two segments
    ends = np.round(segs.reshape(-1, 3), 6)
    _, counts = np.unique(ends, axis=0, return_counts=True)
    assert (counts % 2 == 0).mean() > 0.95
    u, v = plane_basis([0, 1, 0], [0, 0, 1])
    assert np.allclose(v, [0, 0, 1]) and abs(u @ [0, 1, 0]) < 1e-12
    s2 = to_plane_2d(segs.reshape(-1, 3), [0, 0, 0], u, v).reshape(-1, 2, 2)
    # the same surface scaled by 2% is about 2% of the radius (~0.2) away
    m2 = Mesh(m.vertices * 1.02, m.faces)
    s2b = to_plane_2d(plane_section(m2.vertices, m2.faces, [0, 0, 0], [0, 1, 0]).reshape(-1, 3),
                      [0, 0, 0], u, v).reshape(-1, 2, 2)
    g = gap_analysis(s2, s2b)
    assert 0.1 < g.mean < 0.4 and g.max < 0.6
    g0 = gap_analysis(s2, s2)
    assert g0.max < 1e-9


def _edge_use_counts(m):
    e = np.sort(np.concatenate([m.faces[:, [0, 1]], m.faces[:, [1, 2]], m.faces[:, [2, 0]]]), 1)
    _, cnt = np.unique(e, axis=0, return_counts=True)
    return cnt


def test_model_builder_watertight():
    from proview.model_builder import BuildError, BuildOptions, build_model, signed_volume

    # an open, wavy height-field "scan" with the open edge at the bottom
    g = np.linspace(-12, 12, 49)
    X, Y = np.meshgrid(g, g, indexing="ij")
    Z = 8 + 2.5 * np.cos(X / 3) * np.cos(Y / 2.5) - 0.02 * (X ** 2 + Y ** 2)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    f = []
    for i in range(48):
        for j in range(48):
            q = i * 49 + j
            f += [(q, q + 49, q + 1), (q + 1, q + 49, q + 50)]
    scan = Mesh(v, np.array(f))
    vols = {}
    for name, opts in (("solid", BuildOptions(hollow=False)),
                       ("hollow", BuildOptions(honeycomb=False, voxel=0.3)),
                       ("honey", BuildOptions(voxel=0.3, cell=5)),
                       ("exact", BuildOptions(hollow=False, edge_smooth=0, trim=False))):
        m = build_model(scan, opts)
        assert (_edge_use_counts(m) == 2).all(), name  # closed, manifold edges
        vols[name] = signed_volume(m.vertices, m.faces)
        assert vols[name] > 0
        # the scan surface is kept (exactly, away from the smoothed open edge)
        if opts.edge_smooth == 0:
            from scipy.spatial import cKDTree
            assert cKDTree(m.vertices).query(scan.vertices)[0].max() < 1e-6
    assert vols["hollow"] < vols["honey"] < vols["solid"]
    # trimming keeps everything above the cut exactly
    # (this test surface is a dome, not a dental arch: use its own orientation)
    trimmed = build_model(scan, BuildOptions(hollow=False, edge_smooth=0, auto_orient=False))
    from proview.model_builder import boundary_loops as _bl
    edge = max(_bl(scan.faces), key=len)
    from proview.model_builder import trim_level
    z_cut = trim_level(scan.vertices, edge, BuildOptions())
    above = scan.vertices[scan.vertices[:, 2] > z_cut + 1.0]
    from scipy.spatial import cKDTree
    assert cKDTree(trimmed.vertices).query(above)[0].max() < 1e-6
    assert (_edge_use_counts(trimmed) == 2).all()
    # a scan stored inside-out gives the same, correctly oriented model
    inv = build_model(Mesh(v, np.array(f)[:, ::-1]), BuildOptions(voxel=0.3, cell=5))
    assert (_edge_use_counts(inv) == 2).all()
    assert abs(signed_volume(inv.vertices, inv.faces) - vols["honey"]) < 1e-6 * vols["honey"] + 1e-3
    # consistent orientation: every directed edge occurs once
    de = np.concatenate([inv.faces[:, [0, 1]], inv.faces[:, [1, 2]], inv.faces[:, [2, 0]]])
    assert len(np.unique(de, axis=0)) == len(de)
    # an upper-jaw style scan (teeth down) is detected and built the same way
    upper = build_model(Mesh(v * [1, 1, -1], np.array(f)[:, ::-1]), BuildOptions(hollow=False))
    assert (_edge_use_counts(upper) == 2).all()
    assert abs(signed_volume(upper.vertices, upper.faces) - vols["solid"]) < 0.02 * vols["solid"]
    # the base was added on the edge side: above the teeth for an upper jaw (teeth down)
    flipped_z = (v * [1, 1, -1])[:, 2]
    assert upper.vertices[:, 2].max() > flipped_z.mean() + 2.0
    assert upper.vertices[:, 2].min() > flipped_z.min() - 1e-6  # nothing added below the teeth
    # without automatic orientation it is refused with a clear message
    try:
        build_model(Mesh(v * [1, 1, -1], np.array(f)[:, ::-1]), BuildOptions(hollow=False, auto_orient=False))
        raise AssertionError("expected BuildError")
    except BuildError:
        pass
    # two separate arches in one mesh -> one model each
    from proview.mesh import merge_meshes
    from proview.model_builder import build_models

    two = merge_meshes([scan, Mesh(scan.vertices + [40, 0, 0], scan.faces)])
    models = build_models(two, BuildOptions(hollow=False))
    assert len(models) == 2 and all((_edge_use_counts(mm) == 2).all() for mm in models)


def test_fill_holes_smooth_and_closed():
    from proview.model_builder import boundary_loops
    from proview.repair import fill_holes

    m = bumpy_mesh(80, 60)
    # punch a hole: remove faces around one point
    c = m.face_centroids()
    hole = np.linalg.norm(c - m.vertices[1500], axis=1) < 2.5
    holed = m.remove_faces(hole)
    loops_before = boundary_loops(holed.faces)
    fixed, filled, remaining = fill_holes(holed, max_size=50, keep=max(loops_before, key=len))
    assert filled == len(loops_before) - 1 and remaining == 1
    assert len(boundary_loops(fixed.faces)) == 1  # only the kept (largest) edge stays open
    # the patch is smooth: new vertices lie close to the original surface
    from scipy.spatial import cKDTree
    d, _ = cKDTree(m.vertices).query(fixed.vertices[holed.n_vertices:])
    assert d.max() < 0.8


def test_undercut_depth_on_mushroom():
    """A cap wider than its stem: the stem and the cap's underside are undercut by the overhang."""
    from proview.survey import undercut_depth

    def ring(r, z, n=96):
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.stack([r * np.cos(t), r * np.sin(t), np.full(n, z)], 1)

    n = 96
    profile = [(3.0, 0.0), (3.0, 4.0), (5.0, 4.0), (5.0, 6.0), (0.01, 6.0)]  # stem r=3, cap r=5
    v = np.vstack([ring(r, z, n) for r, z in profile])
    f = []
    for k in range(len(profile) - 1):
        for i in range(n):
            a, b = k * n + i, k * n + (i + 1) % n
            f += [(a, b, a + n), (b, b + n, a + n)]
    f = np.array(f)
    depth = undercut_depth(v, f, [0, 0, 1], cell=0.1)
    cen = v[f].mean(1)
    rad = np.linalg.norm(cen[:, :2], axis=1)
    stem = (cen[:, 2] < 3.9) & (rad < 3.2)
    top = cen[:, 2] > 5.9
    side = (rad > 4.9) & (cen[:, 2] > 4.1) & (cen[:, 2] < 5.9)
    assert (depth[top] == 0).all()                      # visible from above
    assert np.median(depth[side]) < 0.3                 # the cap's rim is the height of contour
    assert abs(np.median(depth[stem]) - 2.0) < 0.3      # overhang is 5 - 3 = 2 mm
    # from the side everything on the far side / under the cap changes, top is now undercut partly
    assert (undercut_depth(v, f, [0, 0, -1], cell=0.1)[top] > 0).all()


def test_fuse_joins_overlapping_scans():
    """A scan with a hole and a smaller scan sitting in it become one connected, manifold surface."""
    from scipy.spatial import Delaunay

    from proview.fuse import fuse_meshes
    from proview.model_builder import boundary_loops

    g = np.arange(-10, 10.01, 0.5)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    pts = pts[np.hypot(*pts.T) > 4]
    tri = Delaunay(pts).simplices
    tri = tri[np.hypot(*pts[tri].mean(1).T) > 4]
    base = Mesh(np.c_[pts, np.zeros(len(pts))], tri)
    base = Mesh(base.vertices, np.where((base.face_normals()[:, 2] < 0)[:, None], tri[:, ::-1], tri))
    # insert: a ring from r=1 to r=3.2 with a 0.8 mm gap to the hole, slightly above
    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    rs = np.arange(1.0, 3.21, 0.4)
    v = np.array([(r * np.cos(t), r * np.sin(t), 0.05) for r in rs for t in a])
    f = []
    for k in range(len(rs) - 1):
        for i in range(40):
            p, q = k * 40 + i, k * 40 + (i + 1) % 40
            f += [(p, q, p + 40), (q, q + 40, p + 40)]
    ins = Mesh(v, np.array(f)[:, ::-1])  # facing up like the base
    out, joined = fuse_meshes([base, ins], gap=1.0)
    assert joined == 1
    assert out.connected_components()[0] == 1
    e = np.concatenate([out.faces[:, [0, 1]], out.faces[:, [1, 2]], out.faces[:, [2, 0]]])
    assert len(np.unique(e, axis=0)) == len(e)  # consistently oriented, no edge used twice the same way
    assert len(boundary_loops(out.faces)) == 2  # outer edge of the base + inner edge of the ring


def test_fuse_leaves_far_edges_open():
    """Where the edges of two scans part, no long bridging triangles are made."""
    from scipy.spatial import Delaunay

    from proview.fuse import fuse_meshes

    g = np.arange(-10, 10.01, 0.5)
    X, Y = np.meshgrid(g, g)
    pts = np.stack([X.ravel(), Y.ravel()], 1)
    tri = Delaunay(pts).simplices
    base = Mesh(np.c_[pts, np.zeros(len(pts))], tri)
    base = Mesh(base.vertices, np.where((base.face_normals()[:, 2] < 0)[:, None], tri[:, ::-1], tri))
    # a patch lying on the base for x < 6, then bending far away from it
    X, Y = np.meshgrid(np.arange(2, 20.01, 0.4), np.arange(-3, 3.01, 0.4))
    Z = 0.05 + np.where(X > 6, (X - 6) ** 1.5, 0)
    v = np.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    nx = X.shape[1]
    f = [(q, q + 1, q + nx) for r in range(X.shape[0] - 1) for c in range(nx - 1) for q in [r * nx + c]]
    f += [(q + 1, q + nx + 1, q + nx) for r in range(X.shape[0] - 1) for c in range(nx - 1) for q in [r * nx + c]]
    out, joined = fuse_meshes([base, Mesh(v, np.array(f))], gap=1.0)
    assert joined == 1
    t = out.vertices[out.faces]
    assert np.linalg.norm(t - np.roll(t, 1, axis=1), axis=2).max() < 4.0


def test_text_label_engrave_closed():
    """Engraving text keeps a closed model closed and in one piece."""
    from PySide6.QtGui import QGuiApplication
    from scipy.spatial import ConvexHull

    from proview.model_builder import boundary_loops
    from proview.text_label import apply_text

    _app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 160, endpoint=False), np.linspace(0, np.pi, 80))
    pts = np.stack([20 * np.cos(u) * np.sin(v), 12 * np.sin(u) * np.sin(v), 10 * np.cos(v)], -1).reshape(-1, 3)
    f = ConvexHull(pts).simplices.copy()
    m = Mesh(pts, f)
    flip = np.einsum("ij,ij->i", m.face_normals(), m.face_centroids()) < 0
    f[flip] = f[flip][:, ::-1]
    for depth in (-0.5, 0.5):
        out = apply_text(Mesh(pts, f), [0, -12, 0], [0, -1, 0], [0, 0, 1], "A1, b/2", 3.0, depth)
        assert not boundary_loops(out.faces)
        assert out.connected_components()[0] == 1
        e = np.concatenate([out.faces[:, [0, 1]], out.faces[:, [1, 2]], out.faces[:, [2, 0]]])
        assert len(np.unique(e, axis=0)) == len(e)


def test_case_steps_roundtrip(tmp_path):
    """A case stores every step; unchanged imports keep only their file location."""
    from proview.cases import Case, CaseInfo, ModelState, list_cases, mesh_hash
    from proview.mesh import save_ply

    v = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1.0]])
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    src = tmp_path / "scan.ply"
    scan = Mesh(v, f)
    save_ply(str(src), scan)
    case = Case.create(str(tmp_path / "cases"), CaseInfo("أحمد علي", "Dr. Sara", "2026-11-14", case_no="17"))
    assert os.path.basename(case.path) == "2026-11-14_أحمد علي"
    s1 = ModelState("scan", mesh_hash(scan), None, str(src), np.eye(4).ravel().tolist(), "Stone - Blue",
                    [0.5, 0.6, 0.9])
    case.add_step("Import", [s1])
    edited = Mesh(v * 2, f)
    h, rel = case.store_mesh(edited)
    s2 = ModelState("scan", h, rel, str(src), np.eye(4).ravel().tolist(), "Stone - Blue", [0.5, 0.6, 0.9])
    case.add_step("Cut", [s2])
    case.add_step("Cut", [s2], replace_last=True)  # same tool again: no extra step
    again = Case.load(case.path)
    assert [s["label"] for s in again.steps] == ["Import", "Cut"]
    assert np.allclose(again.load_state_mesh(again.step_states(1)[0]).vertices, v)  # from the original file
    assert np.allclose(again.load_state_mesh(again.step_states()[0]).vertices, v * 2)  # copy in the case
    assert again.info.patient == "أحمد علي"
    assert [c.path for c in list_cases(str(tmp_path / "cases"))] == [case.path]


def test_text_on_base_wall_near_edge():
    """Text clicked close to the bottom of a built model's base moves up to fit; model stays closed."""
    from PySide6.QtGui import QGuiApplication

    from proview.model_builder import BuildOptions, boundary_loops, build_model
    from proview.text_label import apply_text

    _app = QGuiApplication.instance() or QGuiApplication([])  # noqa: F841
    g = np.linspace(-10, 10, 41)
    X, Y = np.meshgrid(g, g, indexing="ij")
    Z = 6 + 2 * np.cos(X / 3) * np.cos(Y / 3) - 0.04 * (X ** 2 + Y ** 2)
    sv = np.stack([X, Y, Z], -1).reshape(-1, 3)
    sf = [(q, q + 41, q + 1) for i in range(40) for j in range(40) for q in [i * 41 + j]]
    sf += [(q + 1, q + 41, q + 42) for i in range(40) for j in range(40) for q in [i * 41 + j]]
    m = build_model(Mesh(sv, np.array(sf)), BuildOptions(voxel=0.4, base_height=6, trim=False, hollow=True,
                                                          auto_orient=False))
    z0 = m.vertices[:, 2].min()
    fn, c = m.face_normals(), m.face_centroids()
    cand = np.flatnonzero((fn[:, 0] < -0.9) & (np.abs(c[:, 1]) < 3) & (c[:, 2] < z0 + 5))
    k = cand[np.argmin(c[cand, 0])]
    p = c[k].copy()
    p[2] = z0 + 0.5  # too low for the label: it has to move up
    out = apply_text(m, p, fn[k], [0, 0, 1], "AB 12", 3.0, -0.5, face=int(k))
    assert not boundary_loops(out.faces)
    assert out.connected_components()[0] == 1


def _revolve(R, flat, top, bottom, nt=64, nz=40):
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


def test_implant_library_and_identification(tmp_path):
    """exocad-style config.xml is read; the scanned scan body is matched to the right library entry and the
    implant platform / axis come out where the analog is."""
    from proview.implant_fit import identify, measure, platform_in_library, scan_site, suggest, Rules
    from proview.implant_lib import scan_library
    from proview.mesh import merge_meshes, save_stl

    cfg = """<?xml version="1.0" encoding="utf-8"?>
<!-- Created with exoImplantEditor -->
<ImplantLibraryEntry xmlns:xsd="http://www.w3.org/2001/XMLSchema">
  <AxisOcclusal><x>0</x><y>0</y><z>1</z></AxisOcclusal>
  <MarkerFilename>{m}</MarkerFilename>
  <DisplayInformation>{n}</DisplayInformation>
  <AxisScrewChannelMaxUserAngle IsDesignConstraint="true">20</AxisScrewChannelMaxUserAngle>
  <TypeConfig><ImplantTypeConfig>
    <ImplantFilename>Analog.STL</ImplantFilename><DisplayInformation>{n} implant</DisplayInformation>
    <SubtypeConfig>
      <ImplantSubtypeConfig><SupportFilename>b.stl</SupportFilename><DisplayInformation>TB-W_H4.0</DisplayInformation></ImplantSubtypeConfig>
      <ImplantSubtypeConfig><SupportFilename>b.stl</SupportFilename><DisplayInformation>TB-W_H5.5</DisplayInformation></ImplantSubtypeConfig>
    </SubtypeConfig>
  </ImplantTypeConfig></TypeConfig>
</ImplantLibraryEntry>"""
    bodies = {"OneFlat": _revolve(2.0, 1.3, 10, -1), "Wide": _revolve(2.5, 1.7, 10, -1)}
    for name, b in bodies.items():
        d = tmp_path / name
        d.mkdir()
        save_stl(str(d / f"{name}.stl"), b)
        save_stl(str(d / "analog.stl"), _revolve(2.0, None, 0, -12))  # file case differs from the config
        (d / "config.xml").write_text(cfg.format(m=f"{name}.stl", n=name), encoding="utf-8")
    entries, report = scan_library(str(tmp_path))
    assert len(entries) == 2 and all(r["readable"] == 1 for r in report)
    assert [s.height for s in entries[0].types[0].subtypes] == [4.0, 5.5]
    # scan: the top of "OneFlat", tilted 8 degrees and moved
    sb = bodies["OneFlat"]
    part = sb.keep_faces((sb.vertices[sb.faces][:, :, 2] > 3).all(1))
    a = np.radians(8)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    t = np.array([4.0, 2.0, -1.0])
    scan = merge_meshes([part])
    wv = scan.vertices @ R.T + t
    site = scan_site(wv, scan.faces, R @ [-2.0, 0, 8] + t, hint_up=R @ [0, 0, 1])
    matches = identify(site, entries)
    assert matches[0].entry.name == "OneFlat"
    p_lib, a_lib = platform_in_library(matches[0].entry, matches[0].shape)
    platform = matches[0].T[:3, :3] @ p_lib + matches[0].T[:3, 3]
    axis = matches[0].T[:3, :3] @ a_lib
    assert np.linalg.norm(platform - t) < 0.05
    meas = measure(site, platform, axis, occlusal=[0, 0, 1])
    assert abs(meas.angulation - 8) < 0.5
    assert suggest(meas, Rules(), matches[0].entry).kind.startswith("Straight")


def test_fuse_closed_crown_on_scan():
    """A closed part (pontic / crown) fused with a scan becomes one surface without a gap around it."""
    from scipy.spatial import Delaunay

    from proview.fuse import fuse_meshes
    from proview.model_builder import boundary_loops, signed_volume

    g = np.arange(-8, 8.01, 0.3)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()])
    t = Delaunay(P).simplices
    gum = Mesh(np.column_stack([P, 0.3 * np.sin(P[:, 0] / 4)]), t)
    if gum.face_normals()[:, 2].mean() < 0:
        gum = Mesh(gum.vertices, t[:, ::-1])
    # closed dome sunk 0.3 mm into the gum
    th = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    prof = [(2.5, -0.3), (2.9, 1.0), (3.2, 2.5), (2.9, 4.0), (2.5, 5.5), (1.2, 5.9)]
    rings = [np.column_stack([r * np.cos(th), r * np.sin(th), np.full(72, z)]) for r, z in prof]
    V = np.vstack(rings + [[[0, 0, -0.3]], [[0, 0, 6.0]]])
    F = []
    for k in range(len(prof) - 1):
        for i in range(72):
            a, b = k * 72 + i, k * 72 + (i + 1) % 72
            F += [(a, b, a + 72), (b, b + 72, a + 72)]
    c0, c1 = len(V) - 2, len(V) - 1
    for i in range(72):
        F += [(c0, (i + 1) % 72, i), (c1, (len(prof) - 1) * 72 + i, (len(prof) - 1) * 72 + (i + 1) % 72)]
    pontic = Mesh(V, np.array(F))
    if signed_volume(pontic.vertices, pontic.faces) < 0:
        pontic = Mesh(V, np.array(F)[:, ::-1])
    out, joined = fuse_meshes([gum, pontic], gap=1.0)
    assert joined == 1
    assert out.connected_components()[0] == 1
    assert len(boundary_loops(out.faces)) == 1  # only the scan's own outer edge


def test_fill_only_inside_selection():
    """With a selection only the hole inside it is closed; on a closed model with a channel the
    selected opening is closed and the model stays closed."""
    from scipy.spatial import Delaunay

    from proview.model_builder import boundary_loops
    from proview.repair import fill_in_selection

    g = np.arange(-10, 10.01, 0.5)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()])
    t = Delaunay(P).simplices
    c = P[t].mean(1)
    holes = (np.hypot(c[:, 0] - 4, c[:, 1]) < 1.2) | (np.hypot(c[:, 0] + 4, c[:, 1]) < 1.2)
    scan = Mesh(np.column_stack([P, np.zeros(len(P))]), t).remove_faces(holes)
    assert len(boundary_loops(scan.faces)) == 3
    sel = np.hypot(scan.face_centroids()[:, 0] - 4, scan.face_centroids()[:, 1]) < 2.0
    out, n = fill_in_selection(scan, sel)
    assert n == 1 and len(boundary_loops(out.faces)) == 2  # the other hole stays open


def test_find_and_close_screw_channel():
    """A screw channel through a closed crown is found and its top is closed; the crown stays closed."""
    from proview.model_builder import boundary_loops, signed_volume
    from proview.repair import channel_openings, close_channel, find_channels

    nt = 60
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    prof = []
    for (r0, z0), (r1, z1) in zip([(1.2, 0), (3, 0), (3.3, 3), (3, 6), (2, 7), (1.2, 7)],
                                  [(3, 0), (3.3, 3), (3, 6), (2, 7), (1.2, 7), (1.2, 0)]):
        k = max(1, int(np.hypot(r1 - r0, z1 - z0) / 0.2))
        prof += [(r0 + (r1 - r0) * t, z0 + (z1 - z0) * t) for t in np.linspace(0, 1, k, endpoint=False)]
    V = np.vstack([np.column_stack([r * np.cos(th), r * np.sin(th), np.full(nt, z)]) for r, z in prof])
    n = len(prof)
    F = []
    for k in range(n):
        for i in range(nt):
            a, b = k * nt + i, k * nt + (i + 1) % nt
            a2, b2 = ((k + 1) % n) * nt + i, ((k + 1) % n) * nt + (i + 1) % nt
            F += [(a, b, a2), (b, b2, a2)]
    crown = Mesh(V, np.array(F))
    if signed_volume(crown.vertices, crown.faces) < 0:
        crown = Mesh(V, np.array(F)[:, ::-1])
    chs = find_channels(crown)
    assert len(chs) == 1 and abs(2 * chs[0].radius - 2.4) < 0.1
    assert channel_openings(crown, chs[0]) == (True, True)
    up = chs[0].centre + chs[0].axis * (50 if chs[0].axis[2] > 0 else -50)
    closed, ok = close_channel(crown, chs[0], up)
    assert ok and not boundary_loops(closed.faces)
    e = np.sort(np.concatenate([closed.faces[:, [0, 1]], closed.faces[:, [1, 2]], closed.faces[:, [2, 0]]]), 1)
    assert np.unique(e, axis=0, return_counts=True)[1].max() == 2  # manifold
    left = find_channels(closed)
    assert all(sum(channel_openings(closed, c)) == 1 for c in left)  # only the bottom stays open


def test_pick_hole_and_fill_blind_channel():
    """Clicking a hole wall finds that hole's ends (a stepped hole: only the clicked part); closing a
    channel open at one end fills it solid and leaves the wider seat below untouched."""
    from proview.model_builder import boundary_loops, signed_volume
    from proview.repair import channel_at, channel_openings, close_channel

    nt = 64
    th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
    corners = [(1.85, 0), (3.2, 0), (3.4, 3), (3.1, 6), (2, 7), (1.15, 7), (1.15, 3), (1.85, 3), (1.85, 0)]
    prof = []
    for (r0, z0), (r1, z1) in zip(corners[:-1], corners[1:]):
        k = max(1, int(np.hypot(r1 - r0, z1 - z0) / 0.2))
        prof += [(r0 + (r1 - r0) * t, z0 + (z1 - z0) * t) for t in np.linspace(0, 1, k, endpoint=False)]
    V = np.vstack([np.column_stack([r * np.cos(th), r * np.sin(th), np.full(nt, z)]) for r, z in prof])
    n = len(prof)
    F = []
    for k in range(n):
        for i in range(nt):
            a, b = k * nt + i, k * nt + (i + 1) % nt
            a2, b2 = ((k + 1) % n) * nt + i, ((k + 1) % n) * nt + (i + 1) % nt
            F += [(a, b, a2), (b, b2, a2)]
    crown = Mesh(V, np.array(F))
    if signed_volume(crown.vertices, crown.faces) < 0:
        crown = Mesh(V, np.array(F)[:, ::-1])
    ch = channel_at(crown, [1.15, 0, 5.0])
    assert abs(2 * ch.radius - 2.3) < 0.1 and abs((ch.h1 - ch.h0) - 3.95) < 0.3
    m1, ok = close_channel(crown, ch, [0, 0, 60])
    assert ok and not boundary_loops(m1.faces)
    ch2 = channel_at(m1, [1.15, 0, 4.0])
    assert sum(channel_openings(m1, ch2)) == 1
    m2, ok = close_channel(m1, ch2, [0, 0, -60])
    assert ok and not boundary_loops(m2.faces) and m2.connected_components()[0] == 1
    seat = channel_at(m2, [1.85, 0, 1.5])
    assert seat is not None and abs(2 * seat.radius - 3.7) < 0.1


def test_join_layers_crown_shells():
    """A crown made of an outer and an inner open surface becomes one closed part."""
    from proview.fuse import join_layers
    from proview.mesh import merge_meshes
    from proview.model_builder import boundary_loops, signed_volume

    def dome(corners, nt, outward):
        prof = []
        for (r0, z0), (r1, z1) in zip(corners[:-1], corners[1:]):
            k = max(1, int(np.hypot(r1 - r0, z1 - z0) / 0.25))
            prof += [(r0 + (r1 - r0) * t, z0 + (z1 - z0) * t) for t in np.linspace(0, 1, k, endpoint=False)]
        prof.append(corners[-1])
        th = np.linspace(0, 2 * np.pi, nt, endpoint=False)
        V = list(np.vstack([np.column_stack([r * np.cos(th), r * np.sin(th), np.full(nt, z)]) for r, z in prof]))
        F = []
        n = len(prof)
        for k in range(n - 1):
            for i in range(nt):
                a, b = k * nt + i, k * nt + (i + 1) % nt
                F += [(a, b, a + nt), (b, b + nt, a + nt)]
        c = len(V)
        V.append([0, 0, prof[-1][1] + 0.3])
        F += [(c, (n - 1) * nt + i, (n - 1) * nt + (i + 1) % nt) for i in range(nt)]
        m = Mesh(np.array(V), np.array(F))
        s = np.einsum("ij,ij->i", m.face_normals(), m.face_centroids() - [0, 0, 2]).mean()
        return Mesh(m.vertices, m.faces[:, ::-1]) if (s < 0) == outward else m

    outer = dome([(3.0, 0.0), (3.4, 3.0), (3.0, 6.0), (1.5, 7.2), (0.2, 7.5)], 72, True)
    inner = dome([(2.4, 0.4), (2.6, 3.0), (2.2, 5.0), (1.0, 5.6), (0.2, 5.8)], 60, False)
    out, n = join_layers(merge_meshes([outer, inner]), 1.5)
    # the inspector sees two layers (not two holes) and Repair all joins them, keeping the crown hollow
    from proview.inspect_mesh import analyze, repair_all

    rep = analyze(merge_meshes([outer, inner]), keep_outer_edge=False)
    assert rep.count("layers") == 1 and rep.count("hole") == 0, rep.summary
    fixed = repair_all(merge_meshes([outer, inner]), keep_outer_edge=False)
    rep = analyze(fixed)
    assert rep.closed and rep.n_parts == 1 and not rep.issues, rep.summary
    assert abs(signed_volume(fixed.vertices, fixed.faces)) < 0.7 * abs(signed_volume(outer.vertices, outer.faces))
    assert n == 1 and out.connected_components()[0] == 1
    assert not boundary_loops(out.faces) and signed_volume(out.vertices, out.faces) > 0


def test_inspect_finds_and_repairs():
    """The inspector marks holes, flipped / degenerate / non-manifold spots and loose pieces;
    Repair all leaves one closed part."""
    from scipy.spatial import ConvexHull

    from proview.inspect_mesh import analyze, repair_all
    from proview.mesh import merge_meshes

    rng = np.random.default_rng(0)
    pts = rng.normal(size=(3000, 3))
    pts = pts / np.linalg.norm(pts, axis=1, keepdims=True) * 10
    f = ConvexHull(pts).simplices.copy()
    m = Mesh(pts, f)
    out = np.einsum("ij,ij->i", m.face_normals(), m.face_centroids()) < 0
    f[out] = f[out][:, ::-1]
    c = Mesh(pts, f).face_centroids()
    hole = np.linalg.norm(c - [10, 0, 0], axis=1) < 2.0
    flipped = np.linalg.norm(c - [0, 10, 0], axis=1) < 2.0
    f[flipped] = f[flipped][:, ::-1]
    f = f[~hole]
    e0 = f[100]
    V = np.vstack([pts, pts[e0[0]] + [0, 0, 3]])
    F = np.vstack([f, [[e0[0], e0[1], len(pts)]], [[f[5][0], f[5][0], f[5][1]]]])
    broken = merge_meshes([Mesh(V, F), Mesh(np.array([[30, 0, 0], [31, 0, 0], [30, 1, 0.0]]), np.array([[0, 1, 2]]))])
    rep = analyze(broken)
    for kind in ("hole", "nonmanifold", "loose", "degenerate", "flipped"):
        assert rep.count(kind) >= 1, (kind, rep.summary)
    fixed = analyze(repair_all(broken))
    assert fixed.closed and not fixed.issues and fixed.n_parts == 1, fixed.summary
    # an open scan: its outer edge is an edge, not a hole, and is kept
    cap = Mesh(pts, f[Mesh(pts, f).face_centroids()[:, 2] > -5])
    rep = analyze(cap)
    assert rep.count("edge") == 1 and rep.count("hole") == 1, rep.summary
    assert analyze(repair_all(cap)).count("edge") == 1


@pytest.mark.parametrize("tilt", [0, 12, 28])
def test_angle_tool_reads_axis_and_view_angle(tilt):
    """The angle tool finds a tilted scan body's axis without a library; the angle to a view
    direction is right, does not depend on the line's sign, and follows the model."""
    from proview.angle_tool import angle_between, read_scan_body, tube, with_angle

    a = np.radians(tilt)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    th = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    z = np.linspace(0, 9, 37)
    V = np.array([[2 * np.cos(t), 2 * np.sin(t), h] for h in z for t in th])
    F = []
    for k in range(len(z) - 1):
        for i in range(64):
            p, q = k * 64 + i, k * 64 + (i + 1) % 64
            F += [(p, q, p + 64), (q, q + 64, p + 64)]
    V += np.random.default_rng(0).normal(0, 0.01, V.shape)

    class M:
        mesh = Mesh(V @ R.T, np.array(F))
        matrix = np.eye(4)

        def world_geometry(self):
            return (self.mesh.vertices,)

    m = M()
    s = read_scan_body(m, R @ np.array([0, -2.0, 6.0]), np.array([0, 0, 1.0]))
    axis = R @ np.array([0, 0, 1.0])
    assert angle_between(s.axis, axis) < 1.0 and s.axis @ axis > 0
    assert abs(s.diameter - 4) < 0.1
    off = s.centre - (s.centre @ axis) * axis
    assert np.linalg.norm(off) < 0.1 and abs(s.centre @ axis - 9) < 0.5
    s.view = [0, 0, -1.0]  # seen from below: the same line
    assert abs(s.angle - tilt) < 1.0 and s.view[2] > 0
    s.view = with_angle(s.axis, [0, 1.0, 0.2], 17)
    assert abs(s.angle - 17) < 1e-6 and s.view[1] > 0.2
    m.matrix = np.eye(4)
    m.matrix[:3, :3] = R
    m.matrix[:3, 3] = [5, 0, 0]
    assert abs(s.angle - 17) < 1e-6 and angle_between(s.axis, R @ axis) < 1.0
    tv, tf = tube(np.zeros(3), np.array([0, 0, 10.0]), 1.0)
    from proview.model_builder import signed_volume

    assert 30 < signed_volume(tv, tf) < 31.5


@pytest.mark.parametrize("tilt,az,click", [(18, 40, (3.4, 0.4, 0)), (10, 200, (1.0, 2.2, -1.5)), (25, 300, (1.25, 0, -0.5))])
def test_angle_tool_wing_scan_body(tilt, az, click):
    """A flat, wing-shaped scan body (bar with a screw hole on a round stem): the axis is that of the
    hole and stem, wherever it is clicked - not that of a rounded corner of the bar."""
    from scipy import ndimage

    from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
    from vtkmodules.vtkCommonDataModel import vtkImageData
    from vtkmodules.vtkFiltersCore import vtkFlyingEdges3D

    from proview.scan_axis import find_axis

    a, z = np.radians(tilt), np.radians(az)
    R = np.array([[np.cos(z), -np.sin(z), 0], [np.sin(z), np.cos(z), 0], [0, 0, 1]]) @ \
        np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    h, top = 0.2, 7.5
    lo = np.array([-9.0, -9.0, -2.0])
    X = np.stack(np.meshgrid(np.arange(-9, 9, h), np.arange(-9, 9, h), np.arange(-2, 10.5, h), indexing="ij"), -1)
    Q = X @ R
    r = np.hypot(Q[..., 0], Q[..., 1])
    t = np.clip((Q[..., 2] - 2) / 2.5, 0, 1)
    bar = np.maximum(np.abs(Q[..., 0]) - (1.8 + 2.7 * t), np.abs(Q[..., 1]) - (1.8 + 0.45 * t))
    bar = np.maximum(np.maximum(bar, r - 4.8), np.maximum(Q[..., 2] - top, 2 - Q[..., 2]))
    solid = np.minimum(bar, np.maximum(r - 1.8, Q[..., 2] - 5))
    solid = np.maximum(solid, np.where(Q[..., 2] > top - 3, 1.25 - r, -9))
    solid = np.minimum(solid, X[..., 2] - 0.4 * np.sin(X[..., 0]) + 0.05 * X[..., 1] ** 2)
    solid = ndimage.gaussian_filter(solid, 0.7)
    im = vtkImageData()
    im.SetDimensions(*solid.shape)
    im.SetSpacing(h, h, h)
    im.SetOrigin(*lo)
    im.GetPointData().SetScalars(numpy_to_vtk(solid.ravel(order="F"), deep=True))
    fe = vtkFlyingEdges3D()
    fe.SetInputData(im)
    fe.SetValue(0, 0.0)
    fe.Update()
    V = vtk_to_numpy(fe.GetOutput().GetPoints().GetData()).astype(float)
    F = vtk_to_numpy(fe.GetOutput().GetPolys().GetConnectivityArray()).reshape(-1, 3)
    V = V + np.random.default_rng(0).normal(0, 0.01, V.shape)
    loc = V[F].mean(1) @ R
    deep = (np.hypot(loc[:, 0], loc[:, 1]) < 1.5) & (loc[:, 2] < top - 1.2) & (loc[:, 2] > top - 3.5)
    F = F[~deep]  # the scanner does not reach far into the hole
    c = V[F].mean(1)
    p = c[np.argmin(np.linalg.norm(c - R @ (np.array(click) + [0, 0, top]), axis=1))]
    look = R @ np.array([0.3, 0.3, 0.9])
    found = find_axis(V, F, p, look)
    assert found is not None and "hole" in found.basis
    assert np.degrees(np.arccos(min(1.0, found.axis @ R[:, 2]))) < 1.0
    off = found.centre - (found.centre @ R[:, 2]) * R[:, 2]
    assert np.linalg.norm(off) < 0.15


def _wavy_sheet(n=70, s=0.2):
    x = np.arange(n) * s
    X, Y = np.meshgrid(x, x, indexing="ij")
    V = np.column_stack([X.ravel(), Y.ravel(), (1.5 * np.sin(X / 6) * np.cos(Y / 7)).ravel()])
    i = np.arange(n * n).reshape(n, n)
    a, b, c, d = i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()
    return Mesh(V, np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])), i


def test_folded_triangles_found_and_repaired():
    from proview.inspect_mesh import analyze, repair_all

    m, i = _wavy_sheet()
    assert {x.kind for x in analyze(m).issues} == {"edge"}
    m.vertices[i[30, 20:24]] += [0.27, 0, 0.01]  # a row of points pushed over its neighbours
    rep = analyze(m)
    assert rep.count("folded") == 1 and "folded spot" in rep.summary
    out = repair_all(m)
    assert {x.kind for x in analyze(out).issues} == {"edge"}
    v = out.vertices
    assert np.abs(v[:, 2] - 1.5 * np.sin(v[:, 0] / 6) * np.cos(v[:, 1] / 7)).max() < 0.05


def test_crossing_surfaces_found():
    from proview.heal import intersecting_faces
    from proview.mesh import merge_meshes

    m, _ = _wavy_sheet(30)
    other = Mesh(np.array([[2.0, 2.03, -3], [4.0, 2.07, -3], [3.0, 2.05, 4]]), np.array([[0, 1, 2]]))
    both = merge_meshes([m, other])
    bad = intersecting_faces(both)
    assert both.n_faces - 1 in bad and 3 < len(bad) < 40
    assert len(intersecting_faces(both, part=both.connected_components()[1])) == 0
    assert len(intersecting_faces(m)) == 0


def test_thin_margin_is_not_a_fold():
    """The two sides of a sharp edge face away from each other, but they are no defect."""
    from proview.heal import folded_faces, intersecting_faces

    m, i = _wavy_sheet(30)
    low = Mesh(m.vertices - np.array([0, 0, 1.0]) * np.clip(m.vertices[:, [0]] * 0.05, 0, 1), m.faces[:, ::-1])
    k = m.n_vertices
    f = np.vstack([m.faces, low.faces + k])
    seam = {int(k + a): int(a) for a in i[0]}
    f = np.vectorize(lambda x: seam.get(int(x), int(x)))(f)
    wedge = Mesh(np.vstack([m.vertices, low.vertices]), f)
    assert len(folded_faces(wedge)) == 0 and len(intersecting_faces(wedge)) == 0


def test_rebuild_keeps_an_existing_opening():
    from proview.heal import grow, rebuild
    from proview.model_builder import boundary_loops
    from proview.triangle_tool import holes_at

    m, i = _wavy_sheet(30)
    sel = np.zeros(m.n_faces, bool)
    sel[0] = True  # at the sheet's edge
    out, n = rebuild(m, grow(m, sel, 1))
    assert n == 0 and len(boundary_loops(out.faces)) == 1
    sel[:] = False
    sel[(m.faces == i[15, 15]).any(1)] = True
    out, n = rebuild(m, sel)
    assert n == 1 and len(boundary_loops(out.faces)) == 1
    pts = m.vertices[np.unique(m.faces[sel])]
    cut = m.remove_faces(sel)
    loops, outer = holes_at(cut, pts)
    assert len(loops) == 1 and outer == 0
    assert holes_at(cut, m.vertices[i[0, :3]]) == ([], 1)


def test_fused_seam_has_no_folds():
    from scipy.spatial import Delaunay

    from proview.fuse import fuse_meshes
    from proview.heal import folded_faces, intersecting_faces

    g = np.arange(-6, 6.01, 0.3)
    X, Y = np.meshgrid(g, g)
    P = np.column_stack([X.ravel(), Y.ravel()]) + np.random.default_rng(4).normal(0, 0.03, (X.size, 2))
    t = Delaunay(P).simplices
    gum = Mesh(np.column_stack([P, 0.3 * np.sin(P[:, 0] / 2)]), t)
    if gum.face_normals()[:, 2].mean() < 0:
        gum = Mesh(gum.vertices, t[:, ::-1])
    a = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    z = np.linspace(-0.4, 5, 20)
    V = np.vstack([np.column_stack([2.8 * np.cos(a), 2.8 * np.sin(a), np.full(90, h)]) for h in z]
                  + [[[0, 0, z[0]]], [[0, 0, z[-1]]]])
    F = []
    for k in range(19):
        for j in range(90):
            p, q = k * 90 + j, k * 90 + (j + 1) % 90
            F += [(p, q, p + 90), (q, q + 90, p + 90)]
    for j in range(90):
        F += [(1800, (j + 1) % 90, j), (1801, 19 * 90 + j, 19 * 90 + (j + 1) % 90)]
    out, joined = fuse_meshes([gum, Mesh(V, np.array(F))], gap=1.0)
    assert joined == 1
    assert len(folded_faces(out)) == 0 and len(intersecting_faces(out)) == 0
