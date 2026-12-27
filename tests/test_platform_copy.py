"""Copying an implant seat (platform + cone + channel) to the place of another one."""
import numpy as np
import pytest

from proview.heal import _open_or_bad, intersecting_faces
from proview.inspect_mesh import orient_consistently
from proview.mesh import Mesh, merge_meshes
from proview.model_builder import boundary_loops, signed_volume
from proview.perfect_hole import _refine, find_hole
from proview.platform_copy import copy_platform, measure_platform, replace_platform, seat_platform


def _turn(ax, ay, az=0.0):
    c, s = np.cos(ax), np.sin(ax)
    X = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    c, s = np.cos(ay), np.sin(ay)
    Y = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    c, s = np.cos(az), np.sin(az)
    return X @ Y @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def _unit(M, at, back=5.0, wave=0.0, rough=0.0, seed=0, n=90, channel=1.2, hexagon=False):
    """A body with an implant seat facing +z: flat ring r 1.7-2.2 at z=0, cone down to the channel."""
    a = np.arange(n) * 2 * np.pi / n
    seat = [(2.2, 0.0), (1.7, 0.0), (1.6, -0.3), (channel, -1.6), (channel, -2.0)]
    prof = seat + [(channel, -z) for z in np.linspace(2.4, back, 6)] + [(5.5, -back), (6.0, -back + 1), (5.0, -1.5), (3.2, -0.6)]
    rng = np.random.default_rng(seed)
    V = []
    for k, (r, z) in enumerate(prof):
        rr = np.full(n, float(r))
        zz = np.full(n, float(z))
        if hexagon and k in (2, 3):
            rr = rr * (1 + 0.05 * np.cos(6 * a))
        if k == len(prof) - 1 or k == len(prof) - 2:
            rr, zz = rr * (1 + wave * np.cos(2 * a + seed)), zz + wave * np.sin(3 * a)
        V.append(np.column_stack([rr * np.cos(a), rr * np.sin(a), zz]))
    m, i = len(prof), np.arange(n)
    j, F = (i + 1) % n, []
    for k in range(m):
        p, q = k * n, (k + 1) % m * n
        F += [np.column_stack([p + i, p + j, q + i]), np.column_stack([p + j, q + j, q + i])]
    V, F = np.vstack(V), np.vstack(F)
    if signed_volume(V, F) < 0:
        F = F[:, ::-1]
    v, _c, f = _refine(V, None, F, 2.0, 0.3)
    if rough:
        r = np.linalg.norm(v[:, :2], axis=1)
        hurt = (r < 2.0) & (v[:, 2] > -1.8) & (np.arctan2(v[:, 1], v[:, 0]) > 0.4)
        v = v + hurt[:, None] * rng.normal(0, rough, v.shape)
    return Mesh(v @ M.T + at, f)


A, AT = _turn(0.1, -0.05), np.array([0.0, 0, 0])
B, BT = _turn(-0.2, 0.25), np.array([20.0, 3, 1])


def _copy(mesh, M, at, **k):
    h = find_hole(mesh, M @ [-1.4, 0, -0.95] + at)
    if h.axis @ M[:, 2] < 0:
        h.axis = -h.axis
    radius, depth = measure_platform(mesh, h)
    return h, radius, depth


def test_size_of_the_seat_is_measured():
    mesh = _unit(A, AT, wave=0.12)
    h, radius, depth = _copy(mesh, A, AT)
    assert h.axis @ A[:, 2] > 0.99995
    assert 2.0 < radius < 2.6
    z = (h.centre - AT) @ A[:, 2] - depth
    assert -3.2 < z < -1.6  # past the cone, into the straight channel


@pytest.mark.parametrize("rough,wave,channel", [(0.0, 0.0, 1.2), (0.08, 0.1, 1.2), (0.15, 0.12, 1.0)])
def test_copy_sits_where_the_old_seat_was(rough, wave, channel):
    source = _unit(A, AT, wave=0.05)
    target = _unit(B, BT, back=6.5, wave=wave, rough=rough, seed=3, channel=channel)
    both = merge_meshes([source, target])
    from proview.perfect_hole import frame

    h, radius, depth = _copy(both, A, AT)
    plat = copy_platform(both, h, radius, depth)
    assert plat.channel is not None and not len(intersecting_faces(Mesh(plat.v, plat.f)))
    seat = seat_platform(plat, both, B @ [-1.35, 0, -1.0] + BT, B[:, 2], frame(h.axis))
    assert np.degrees(np.arccos(min(1, seat.F[2] @ B[:, 2]))) < 0.3
    # the flat ring of the copy is at the old height, on the old axis
    p = (plat.v @ seat.F + seat.centre - BT) @ B
    ring = np.linalg.norm(p[:, :2], axis=1)
    level = p[(np.abs(p[:, 2]) < 0.1) & (ring > 1.75) & (ring < 2.1)]
    assert len(level) > 20 and np.abs(level[:, 2]).max() < 0.02
    out, info = replace_platform(both, plat, seat)
    assert _open_or_bad(out) == 0 and info["crossing"] == 0
    assert out.connected_components()[0] == 2
    # the source is untouched, the roughness is gone
    q = (out.vertices - BT) @ B
    r = np.linalg.norm(q[:, :2], axis=1)
    top = (r > 1.72) & (r < 2.15) & (q[:, 2] > -0.5) & (np.abs(q[:, 2]) < 1)
    assert np.abs(q[top, 2]).max() < 0.03
    before = np.linalg.norm(both.vertices - AT, axis=1) < 9
    after = np.linalg.norm(out.vertices - AT, axis=1) < 9
    assert before.sum() == after.sum()


def test_copy_into_another_coloured_or_inverted_model():
    from proview.perfect_hole import frame

    source = _unit(A, AT)
    h, radius, depth = _copy(source, A, AT)
    plat = copy_platform(source, h, radius, depth)
    target = _unit(B, BT, rough=0.05)
    target = Mesh(target.vertices, target.faces[:, ::-1], np.full((target.n_vertices, 3), 90, np.uint8))
    seat = seat_platform(plat, target, B @ [-1.35, 0, -1.0] + BT, B[:, 2], frame(h.axis))
    out, _info = replace_platform(target, plat, seat)
    assert _open_or_bad(out) == 0 and (out.colors == 90).all()
    assert signed_volume(out.vertices, out.faces) < 0
    assert (orient_consistently(out).faces == out.faces).all()
    lifted = seat.moved(0.2, 10)
    out, _info = replace_platform(target, plat, lifted)
    assert _open_or_bad(out) == 0


def test_hexagon_decides_the_turn():
    from proview.perfect_hole import frame

    source = _unit(A, AT, hexagon=True)
    h, radius, depth = _copy(source, A, AT)
    plat = copy_platform(source, h, radius, depth)
    T = B @ _turn(0, 0, np.radians(20))
    target = _unit(T, BT, hexagon=True)
    seat = seat_platform(plat, target, T @ [-1.35, 0, -1.0] + BT, T[:, 2], frame(h.axis))
    assert seat.match > 0.9 and seat.error < 0.01


def test_torn_target_is_replaced():
    from proview.perfect_hole import frame

    source = _unit(A, AT)
    h, radius, depth = _copy(source, A, AT)
    plat = copy_platform(source, h, radius, depth)
    target = _unit(B, BT, rough=0.05)
    q = (target.face_centroids() - BT) @ B
    r = np.linalg.norm(q[:, :2], axis=1)
    target = target.remove_faces((r < 1.9) & (q[:, 2] > -1.5) & (np.random.default_rng(0).random(len(r)) < 0.2))
    assert _open_or_bad(target) > 0
    seat = seat_platform(plat, target, B @ [-1.35, 0, -1.0] + BT, B[:, 2], frame(h.axis))
    out, _info = replace_platform(target, plat, seat)
    assert not boundary_loops(out.faces) and _open_or_bad(out) == 0
