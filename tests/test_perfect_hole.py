"""Replacing the wall of a round hole by an exact cylinder."""
import numpy as np
import pytest

from proview.heal import _open_or_bad, folded_faces, intersecting_faces
from proview.inspect_mesh import orient_consistently
from proview.mesh import Mesh
from proview.model_builder import boundary_loops
from proview.perfect_hole import Hole, HoleError, find_hole, make_perfect, smallest_clean_radius

O = np.array([3.0, 2, 1])


def _holed_plate(R=1.4, T=4, fillet=0.6, n=80, jag=0.0, seed=0, floor=False):
    """Tilted plate with a filleted hole whose wall is ragged. ``floor``: a blind hole. -> (mesh, axes)"""
    rng = np.random.default_rng(seed)
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    low = 0.0 if floor else -T / 2
    prof = [(0.05, low)] if floor else [(9, -T / 2), (4, -T / 2), (R + 0.5, -T / 2)]
    k0 = len(prof)
    prof += [(R, z) for z in np.linspace(low, T / 2 - fillet, 10)]
    k1 = len(prof) - 1
    prof += [(R + fillet * (1 - np.cos(t)), T / 2 - fillet + fillet * np.sin(t)) for t in np.linspace(0, np.pi / 2, 7)[1:]]
    prof += [(4, T / 2), (9, T / 2)] + ([(9, -T / 2), (0.05, -T / 2)] if floor else [])
    V = []
    for k, (r, z) in enumerate(prof):
        rr = np.full(n, float(r)) + (jag * rng.uniform(-1, 1, n) if k0 < k <= k1 else 0)
        zz = z + 0.4 * np.sin(rr * np.cos(a) / 4) * np.cos(rr * np.sin(a) / 5)
        V.append(np.column_stack([rr * np.cos(a), rr * np.sin(a), zz]))
    m, i = len(prof), np.arange(n)
    F = []
    for k in range(m - 1 if floor else m):
        p, q, j = k * n, (k + 1) % m * n, (i + 1) % n
        F += [np.column_stack([p + i, p + j, q + i]), np.column_stack([p + j, q + j, q + i])]
    V, F = np.vstack(V), np.vstack(F)
    if floor:  # close the small openings in the middle of the floor and the underside
        e = [np.column_stack([np.roll(i, -1)[1:-1], np.zeros(n - 2, int), i[1:-1]]),
             np.column_stack([i[1:-1], np.zeros(n - 2, int), np.roll(i, -1)[1:-1]]) + (m - 1) * n]
        F = np.vstack([F] + e)
    c, s = np.cos(0.3), np.sin(0.3)
    M = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    top = Mesh(V, F)
    up = top.face_normals()[top.face_centroids()[:, 2] > T / 2 - 0.01][:, 2].mean()
    mesh = orient_consistently(Mesh(V @ M.T + O, F if up > 0 else F[:, ::-1]))
    assert not floor or not len(folded_faces(mesh))
    return mesh, M


def _check(mesh, M, R, z=0.8):
    h = find_hole(mesh, M @ [-R, 0, z] + O)
    assert h is not None
    assert abs(h.axis @ M[:, 2]) > np.cos(np.radians(1.5))
    r = smallest_clean_radius(mesh, h)
    assert r is not None and R - 0.05 < r < R + 0.45
    h.radius = r
    out, info = make_perfect(mesh, h)
    assert not len(folded_faces(out)) and not len(intersecting_faces(out))
    # the new wall lies exactly on the cylinder
    d = out.vertices - h.centre
    d = np.linalg.norm(d - np.outer(d @ h.axis, h.axis), axis=1)
    assert (np.abs(d - r) < 1e-5).sum() > 140
    return h, out, info, float(d.min() - r)


@pytest.mark.parametrize("jag,n,R", [(0.0, 80, 1.4), (0.1, 80, 1.4), (0.2, 80, 1.4), (0.15, 160, 0.9)])
def test_perfect_hole_through(jag, n, R):
    mesh, M = _holed_plate(R=R, jag=jag, n=n)
    assert _open_or_bad(mesh) == 0
    _h, out, info, d = _check(mesh, M, R)
    assert info["through"] and _open_or_bad(out) == 0 and abs(d) < 1e-5


def test_perfect_hole_with_missing_wall_and_colours():
    mesh, M = _holed_plate(jag=0.1)
    q = (mesh.face_centroids() - O) @ M
    r = np.linalg.norm(q[:, :2], axis=1)
    gone = (r < 1.6) & (np.abs(q[:, 2]) < 1.5) & (q[:, 0] > 0.3) & (np.random.default_rng(1).random(len(r)) < 0.8)
    mesh = mesh.remove_faces(gone)
    mesh = Mesh(mesh.vertices, mesh.faces, np.full((mesh.n_vertices, 3), 120, np.uint8))
    assert _open_or_bad(mesh) > 0
    _h, out, info, _d = _check(mesh, M, 1.4)
    assert info["through"] and _open_or_bad(out) == 0
    assert out.colors.shape == out.vertices.shape and (out.colors == 120).all()


def test_perfect_hole_blind_keeps_a_floor():
    mesh, M = _holed_plate(jag=0.1, floor=True)
    assert _open_or_bad(mesh) == 0
    h, out, info, _d = _check(mesh, M, 1.4, z=1.0)
    assert not info["through"] and _open_or_bad(out) == 0
    assert 1.8 < info["height"] < 2.6


def test_perfect_hole_single_sheet_and_inverted_model():
    mesh, M = _holed_plate(jag=0.1)
    q = (mesh.face_centroids() - O) @ M
    sheet = mesh.keep_faces(q[:, 2] > -1.0)
    h, out, info, _d = _check(sheet, M, 1.4)
    assert not info["through"] and len(boundary_loops(out.faces)) == 2  # outer edge and the open lower end
    turned = Mesh(mesh.vertices, mesh.faces[:, ::-1])
    _h, out, info, _d = _check(turned, M, 1.4)
    assert info["through"] and _open_or_bad(out) == 0


def test_perfect_hole_refuses_when_the_old_wall_stays():
    mesh, M = _holed_plate(jag=0.2)
    before = mesh.vertices.copy()
    with pytest.raises(HoleError):
        make_perfect(mesh, Hole(O, M[:, 2], 1.35), force=False)
    assert (mesh.vertices == before).all()


def _box(size, n=24):
    g = np.linspace(-1, 1, n + 1)
    A, B = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
    i = np.arange(A.size).reshape(n + 1, n + 1)
    quad = [i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()]
    one = np.vstack([np.column_stack(quad[:3]), np.column_stack([quad[0], quad[2], quad[3]])])
    P, F = [], []
    for k in range(3):
        for s in (-1, 1):
            X = np.zeros((A.size, 3))
            X[:, k], X[:, (k + 1) % 3], X[:, (k + 2) % 3] = s, A, B
            F.append((one if s > 0 else one[:, ::-1]) + len(P) * A.size)
            P.append(X)
    u, inv = np.unique(np.round(np.vstack(P), 9), axis=0, return_inverse=True)
    return Mesh(u * size, inv.ravel()[np.vstack(F)])


@pytest.mark.parametrize("x", [1.7, 2.2, 3.1])
def test_forced_cut_where_the_cylinder_leaves_the_body(x):
    """A thin or missing rim: the cylinder comes out at the side. It is cut all the same."""
    from proview.model_builder import signed_volume

    box = _box([3, 3, 2])
    out, info = make_perfect(box, Hole(np.array([x, 0.1, 0]), np.array([0, 0, 1.0]), 1.5), through=True)
    assert _open_or_bad(out) == 0 and not len(intersecting_faces(out))
    d = np.linalg.norm(out.vertices[:, :2] - [x, 0.1], axis=1)
    assert d.min() > 1.5 - 1e-6
    g = np.linspace(-3, 3, 1201)
    X, Y = np.meshgrid(g, g)
    cut = ((X - x) ** 2 + (Y - 0.1) ** 2 < 1.5 ** 2).mean() * 36 * 4
    assert abs(signed_volume(box.vertices, box.faces) - signed_volume(out.vertices, out.faces) - cut) < 0.3


def test_forced_cut_in_a_torn_surface():
    mesh, M = _holed_plate(jag=0.2)
    q = (mesh.face_centroids() - O) @ M
    r = np.linalg.norm(q[:, :2], axis=1)
    torn = mesh.remove_faces((r < 2.6) & (np.random.default_rng(1).random(len(r)) < 0.25))
    notch = mesh.remove_faces((q[:, 2] > 1.5) & (r > 1.2) & (r < 4) & (np.abs(np.arctan2(q[:, 1], q[:, 0])) < 0.25))
    for m, R in ((torn, 2.0), (notch, 1.7)):
        out, info = make_perfect(m, Hole(O, M[:, 2], R), through=True)
        assert _open_or_bad(m) > 0 and _open_or_bad(out) == 0 and info["gaps"] > 0


def test_floor_is_opened_only_when_asked():
    from proview.perfect_hole import has_floor

    blind, M = _holed_plate(jag=0.1, floor=True)
    hole = Hole(O + M[:, 2], M[:, 2], 1.6)
    assert has_floor(blind, hole) and not has_floor(_holed_plate()[0], hole)
    for through in (False, True):
        out, info = make_perfect(blind, hole, through)
        assert info["through"] == through and _open_or_bad(out) == 0
    with pytest.raises(HoleError):
        make_perfect(blind, Hole(hole.centre, hole.axis, 1.3), False)


def _stepped(n=120, wide=2.4, narrow=1.0, out=9.0):
    """Plate with a wide hole above a narrow one: a shelf lies across the wide hole."""
    from proview.perfect_hole import _refine

    a = np.arange(n) * 2 * np.pi / n
    prof = [(wide, 2), (wide, -1.2), (narrow, -1.2), (narrow, -2), (out, -2), (out, 2)]
    V = np.vstack([np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, float(z))]) for r, z in prof])
    i, j, F = np.arange(n), (np.arange(n) + 1) % n, []
    for k in range(6):
        p, q = k * n, (k + 1) % 6 * n
        F += [np.column_stack([p + i, p + j, q + i]), np.column_stack([p + j, q + j, q + i])]
    m = Mesh(V, np.vstack(F))
    if m.face_normals()[m.face_centroids()[:, 2] > 1.99][:, 2].mean() < 0:
        m = Mesh(V, m.faces[:, ::-1])
    v, _c, f = _refine(m.vertices, None, m.faces, 2.6, 0.35)
    return Mesh(v, f)


@pytest.mark.parametrize("case", ["closed", "large-triangles", "torn", "very-torn", "slit", "loose-shelf"])
def test_nothing_stays_across_the_hole(case):
    """Cutting right through leaves no skin inside, also where the far side is torn."""
    from proview.perfect_hole import _axis_range

    mesh = _stepped() if case != "large-triangles" else _stepped(8, out=30.0)
    c = mesh.face_centroids()
    r = np.linalg.norm(c[:, :2], axis=1)
    low, dice = c[:, 2] < -1.99, np.random.default_rng(0).random(len(c))
    gone = {"torn": low & (r > 2.2) & (r < 4) & (dice < 0.05), "very-torn": low & (r > 2.2) & (r < 4) & (dice < 0.3),
            "slit": low & (r > 2.2) & (np.abs(np.arctan2(c[:, 1], c[:, 0])) < 0.2),
            "loose-shelf": low & (r > 2.45) & (r < 2.9)}.get(case)
    if gone is not None:
        mesh = mesh.remove_faces(gone)
    out, info = make_perfect(mesh, Hole(np.zeros(3), np.array([0, 0, 1.0]), 2.5), through=True)
    across = _axis_range(out.vertices[out.faces][:, :, :2])[0] < 2.5 * 0.98
    assert not across.any()
    assert not boundary_loops(out.faces)
    if case not in ("torn", "very-torn"):
        assert _open_or_bad(out) == 0 and not len(intersecting_faces(out))
