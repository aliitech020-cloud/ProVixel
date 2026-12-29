"""Copying a scan body onto the remains of a damaged one."""
import numpy as np
import pytest

from proview.mesh import Mesh, merge_meshes
from proview.part_copy import body_axis, copy_part, copy_selection, measure_part, place_part, replace_part

PLANES = [(0, 2.6), (62, 2.2), (118, 2.3), (180, 1.5), (241, 2.35), (300, 2.1)]  # direction (deg), distance (mm)


def turn(ax, ay, az):
    def R(a, i, j):
        m = np.eye(3)
        m[i, i] = m[j, j] = np.cos(a)
        m[i, j], m[j, i] = -np.sin(a), np.sin(a)
        return m
    return R(ax, 1, 2) @ R(ay, 0, 2) @ R(az, 0, 1)


def scan(M, at, seed=0, noise=0.008, n=150):
    """Gum with a scan body like a cut-off plate with a slanting roof; top of the axis at ``at``."""
    a = np.arange(n) * 2 * np.pi / n
    wall = np.min([d / np.maximum(np.cos(a - np.radians(t)), 0.15) for t, d in PLANES], 0)
    rows = [(k / 12, 0.0) for k in range(13)] + [(1.0, -h) for h in np.arange(0.2, 6.01, 0.2)]
    V = []
    for s, z in rows:
        x, y = s * wall * np.cos(a), s * wall * np.sin(a)
        roof = -0.9 * np.clip(x - 0.4, 0, None) * (1 + z / 6.0)
        V.append(np.column_stack([x, y, z + roof]))
    rng = np.random.default_rng(seed)
    amp = rng.uniform(0.1, 0.35, 3)
    for r in np.arange(0.25, 9.0, 0.25):
        q = wall + r
        x, y = q * np.cos(a), q * np.sin(a)
        V.append(np.column_stack([x, y, -6 - 0.12 * r + min(r, 2) * amp[0] * np.sin(2 * a + seed) + amp[1] * np.sin(r)]))
    V = np.array(V)
    m, i = len(V), np.arange(n)
    j, F = (i + 1) % n, []
    for k in range(m - 1):
        p, q = k * n, (k + 1) * n
        F += [np.column_stack([p + i, q + i, p + j]), np.column_stack([p + j, q + i, q + j])]
    F = np.vstack(F)
    F = np.where(F < n, 0, F - n + 1)  # the first row is one point
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    V = np.vstack([V[0][:1], V[1:].reshape(-1, 3)])
    V = V + rng.normal(0, noise, V.shape)
    return Mesh(V @ M.T + at, F)


def tear(mesh, M, at, share, seed=1, bend=0.0):
    """Blobs missing from the body (not the gum), with bent edges."""
    rng = np.random.default_rng(seed)
    q = (mesh.face_centroids() - at) @ M
    body = (np.linalg.norm(q[:, :2], axis=1) < 3.4) & (q[:, 2] > -5.6)
    gone = np.zeros(mesh.n_faces, bool)
    mid = q[rng.choice(np.flatnonzero(body), 60)]
    for c in mid:
        if gone[body].mean() > share:
            break
        gone |= body & (np.linalg.norm(q - c, axis=1) < rng.uniform(0.7, 1.6))
    v = (mesh.vertices - at) @ M
    if bend:
        d = np.min(np.linalg.norm(v[:, None] - q[gone][::7][None], axis=2), 1)
        v = v + (np.exp(-(d / 0.4) ** 2) * bend)[:, None] * rng.normal(0, 1, v.shape) * (v[:, 2:] > -5.6)
    return Mesh(v @ M.T + at, mesh.faces).remove_faces(gone)


A, AT = turn(0.12, -0.1, 0.3), np.array([0.0, 0, 0])
B, BT = turn(-0.15, 0.2, 2.2), np.array([24.0, 3, 1])


def take(mesh):
    click = A @ [-1.5, 0.2, -2.0] + AT
    F, c = body_axis(mesh, click, A @ [-0.5, 0, 1.0])
    w, h = measure_part(mesh, F, c, click)
    return copy_part(mesh, F, c, click, w, h), F, c, w, h


def off(part, F, c, seat):
    """Largest distance between the copy's points and where they belong."""
    world = part.v @ F + c
    right = (world - AT) @ A @ B.T + BT
    return np.linalg.norm(part.v @ seat.F + seat.centre - right, axis=1).max()


def test_the_body_is_found_down_to_the_gum():
    part, F, _c, w, h = take(scan(A, AT))
    assert 4.5 < np.ptp(part.v[:, 2]) < 6.6, (w, h)
    assert F[2] @ A[:, 2] > 0.9
    assert np.linalg.norm(part.v[:, :2], axis=1).max() < 4.5


@pytest.mark.parametrize("share,bend,seed", [(0.0, 0.0, 1), (0.35, 0.05, 1), (0.55, 0.1, 2), (0.65, 0.1, 3)])
def test_copy_sits_exactly_on_the_remains(share, bend, seed):
    good = scan(A, AT)
    bad = scan(B, BT, seed=4)
    if share:
        bad = tear(bad, B, BT, share, seed, bend)
    both = merge_meshes([good, bad])
    part, F, c, _w, _h = take(both)
    q = (bad.face_centroids() - BT) @ B
    k = int(np.argmin(np.linalg.norm(q - [-1.5, -0.3, -3.0], axis=1)))
    seat = place_part(part, both, bad.face_centroids()[k], F)
    assert off(part, F, c, seat) < 0.06, (off(part, F, c, seat), seat.match, seat.covered, seat.error)
    assert seat.loose == ""
    out, info = replace_part(both, part, seat)
    assert info["joined"]
    assert out.connected_components()[0] == 2
    # the source is untouched and the new body is whole
    assert (np.linalg.norm(out.vertices - AT, axis=1) < 11).sum() == (np.linalg.norm(both.vertices - AT, axis=1) < 11).sum()
    from proview.model_builder import boundary_loops

    loops = [lp for lp in boundary_loops(out.faces) if np.linalg.norm(out.vertices[lp] - BT, axis=1).min() < 8]
    assert not loops
    from scipy.spatial import cKDTree

    top = part.v[part.v[:, 2] > part.v[:, 2].min() + 2.2] @ seat.F + seat.centre
    assert cKDTree(out.vertices).query(top)[0].max() < 1e-6


def test_a_round_post_warns_that_the_turn_is_open():
    def post(at):
        a = np.arange(80) * 2 * np.pi / 80
        V = [np.column_stack([r * np.cos(a), r * np.sin(a), np.full(80, float(z))])
             for r, z in [(0.02, 0), (1, 0), (2, 0)] + [(2, -h) for h in np.arange(0.25, 6.1, 0.25)] + [(3, -6.1), (6, -6.3), (9, -6.6)]]
        i = np.arange(80)
        j = (i + 1) % 80
        F = [x for k in range(len(V) - 1) for x in (np.column_stack([k * 80 + i, k * 80 + 80 + i, k * 80 + j]),
                                                    np.column_stack([k * 80 + j, k * 80 + 80 + i, k * 80 + 80 + j]))]
        return Mesh(np.vstack(V) + at, np.vstack(F))

    m = merge_meshes([post([0, 0, 0]), post([25.0, 0, 0])])
    click = np.array([-2.0, 0, -2])
    F, c = body_axis(m, click, [-0.3, 0, 1.0])
    w, h = measure_part(m, F, c, click)
    part = copy_part(m, F, c, click, w, h)
    seat = place_part(part, m, [23.0, 0, -3], F)
    assert seat.loose == "turn" and seat.error < 0.02
    moved = (part.v @ seat.F + seat.centre)
    assert abs(moved[:, 2].max()) < 0.03


def test_selected_triangles_are_copied_and_colours_kept():
    good = scan(A, AT)
    good = Mesh(good.vertices, good.faces, np.full((good.n_vertices, 3), 70, np.uint8))
    q = (good.face_centroids() - AT) @ A
    sel = (np.linalg.norm(q[:, :2], axis=1) < 3.5) & (q[:, 2] > -5)
    F, c = body_axis(good, A @ [-1.5, 0.2, -2.0], A[:, 2])
    part = copy_selection(good, sel, F, c)
    assert len(part.f) == sel.sum() and (part.colors == 70).all()
    bad = tear(scan(B, BT, seed=4), B, BT, 0.3)
    bad = Mesh(bad.vertices, bad.faces, np.full((bad.n_vertices, 3), 200, np.uint8))
    seat = place_part(part, bad, B @ [-1.5, 0, -3.0] + BT, F)
    assert off(part, F, c, seat) < 0.06
    out, info = replace_part(bad, part, seat, join=False)
    assert not info["joined"] and out.colors is not None and (out.colors == 70).any()
