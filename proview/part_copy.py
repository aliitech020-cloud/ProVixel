"""Copy a part of a scan (a scan body, for example), match it to what is left of a damaged one, and put it
there instead."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh import Mesh, merge_meshes
from .perfect_hole import frame
from .platform_copy import PlatformError, Seat, _between, _cut_plane, _rot, _samples


class PartError(PlatformError):
    pass


@dataclass
class Part:
    """v in its own directions: z = long axis, out of the jaw; z = 0 at the top."""

    v: np.ndarray
    f: np.ndarray
    colors: np.ndarray | None = None

    @property
    def size(self):
        return float(np.linalg.norm(np.ptp(self.v, axis=0)))


@dataclass
class Placed(Seat):
    covered: float = 0.0  # share of what is left of the old part that the copy lies on
    loose: str = ""  # a movement the remains do not decide: "turn", "slide" or ""

    def moved(self, lift, turn):
        s = super().moved(lift, turn)
        return Placed(s.F, s.centre, self.error, self.match, lift, turn, self.covered, self.loose)


def _labels(f, n):
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]]])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)), directed=False)[1][f[:, 0]]


# ------------------------------------------------------------------ taking the copy
def body_axis(mesh: Mesh, click, out):
    """(directions, top centre) of the scan body at the click; any other part: the way it stands out."""
    from .scan_axis import find_axis

    click, out = np.asarray(click, float), np.asarray(out, float) / np.linalg.norm(out)
    b = find_axis(mesh.vertices, mesh.faces, click, out)
    axis, centre = out, click
    if b is not None:
        axis = b.axis if b.axis @ out > 0 else -b.axis
        centre = np.asarray(b.centre, float) + ((click - b.centre) @ axis) * axis
    F = frame(axis)
    for _ in range(3):
        F, centre, body = _stand(mesh, F, centre, click)
        t = mesh.vertices[body]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = np.linalg.norm(n, axis=1)
        n = n[area > 1e-12] / area[area > 1e-12][:, None]
        w = area[area > 1e-12]
        a = F[2]
        for lim in (0.4, 0.3, 0.2, 0.2):  # the walls run along the axis, whatever shape they have
            wall = np.abs(n @ a) < lim
            if w[wall].sum() < 5:
                break
            ev, V = np.linalg.eigh((n[wall] * w[wall, None]).T @ n[wall] / w[wall].sum())
            if ev[1] < 0.05:  # walls on two sides only: the axis is not decided by them
                break
            new = V[:, 0] if V[:, 0] @ a > 0 else -V[:, 0]
            if new @ F[2] < 0.9:
                break
            a = new
        F = frame(a)
    return _stand(mesh, F, centre, click)[:2]


def _stand(mesh, F, centre, click):
    """(directions, centre at the top, faces of the body) for an axis through about the middle."""
    _w, h, body = _outline(mesh, F, centre, click)
    v = (mesh.vertices[np.unique(body)] - centre) @ F.T
    mid = np.append((v[:, :2].min(0) + v[:, :2].max(0)) / 2, v[:, 2].max())
    return F, centre + mid @ F, body


def measure_part(mesh: Mesh, F, centre, click, deepest=14.0):
    """(width, height) of what stands out around the axis: down to where it runs into the gum."""
    return _outline(mesh, F, centre, click, deepest)[:2]


def _outline(mesh, F, centre, click, deepest=14.0):
    v = (mesh.vertices - centre) @ F.T
    at = (np.asarray(click, float) - centre) @ F.T
    near = np.linalg.norm(v[:, :2] - at[:2], axis=1) < 14
    f = mesh.faces[near[mesh.faces].all(1) & (np.abs(v[mesh.faces][:, :, 2]).max(1) < 20)]
    if not len(f):
        raise PartError("Nothing to copy here")
    c = v[f].mean(1)
    seed = int(np.argmin(np.linalg.norm(c - at, axis=1)))
    r = np.linalg.norm(v[f][:, :, :2], axis=2).max(1)
    last = None
    for h in np.arange(0.2 - c[seed, 2], deepest - c[seed, 2], 0.25):
        use = c[:, 2] > -h
        if not use[seed]:
            continue
        g = f[use]
        lab = _labels(g, len(v))
        mine = lab == lab[int(use[:seed].sum())]
        wide = float(r[use][mine].max())
        if last is not None and wide > last[0] + 0.7:  # suddenly much wider: that is the gum
            break
        last = (wide, h, g[mine])
    if last is None:
        raise PartError("Nothing to copy here")
    return 2 * last[0] + 0.4, max(float(last[1]) - 0.25, 0.8), last[2]


def copy_part(mesh: Mesh, F, centre, click, width, height) -> Part:
    """What is connected to the click within ``width`` around the axis and ``height`` below the top."""
    v = (mesh.vertices - centre) @ F.T
    at = (np.asarray(click, float) - centre) @ F.T
    ok = (np.linalg.norm(v[:, :2], axis=1) < width / 2) & (v[:, 2] < 12)
    f = mesh.faces[ok[mesh.faces].all(1)]
    f = f[v[f][:, :, 2].max(1) > -height]
    if not len(f):
        raise PartError("Nothing to copy here: make the width or the height larger")
    v, col, f = _cut_plane(v, None if mesh.colors is None else mesh.colors.astype(float), f, -float(height))
    f = f[v[f][:, :, 2].mean(1) > -height]
    if not len(f):
        raise PartError("Nothing to copy here: make the height larger")
    lab = _labels(f, len(v))
    f = f[lab == lab[int(np.argmin(np.linalg.norm(v[f].mean(1) - at, axis=1)))]]
    return _pack(v, col, f)


def copy_selection(mesh: Mesh, sel, F, centre) -> Part:
    v = (mesh.vertices - centre) @ F.T
    return _pack(v, mesh.colors, mesh.faces[np.asarray(sel, bool)])


def _pack(v, col, f):
    if len(f) < 20:
        raise PartError("This part is too small to copy")
    used, inv = np.unique(f, return_inverse=True)
    return Part(v[used], inv.reshape(-1, 3),
                None if col is None else np.clip(np.round(col[used]), 0, 255).astype(np.uint8))


# ------------------------------------------------------------------ matching
def _pairs(p, pn, q, qn, tree, F, c, cap, reach):
    x, n = p @ F + c, pn @ F
    d, i = tree.query(x, distance_upper_bound=reach)
    ok = np.isfinite(d)
    i = np.where(ok, i, 0)
    e = ((x - q[i]) * qn[i]).sum(1)
    ok &= (np.abs(e) < cap) & ((n * qn[i]).sum(1) > 0.7)
    return x[ok], qn[i[ok]], e[ok], ok


def _settle(p, pn, q, qn, tree, F, c, rounds, start, end):
    """Closest-surface fit that lets go of everything that does not belong together (torn edges, gum)."""
    for k in range(rounds):
        cap = max(start * (end / start) ** (k / max(rounds * 0.6, 1)), end)
        x, n, e, _ok = _pairs(p, pn, q, qn, tree, F, c, cap, cap + 0.15)
        if len(x) < 25:
            break
        mid = x.mean(0)
        wt = (1 - (e / cap) ** 2) ** 2
        A = np.hstack([np.cross(x - mid, n), n]) * wt[:, None]
        s = np.linalg.lstsq(np.vstack([A, 5e-5 * wt.sum() * np.eye(6)]), np.append(-e * wt, np.zeros(6)), rcond=1e-6)[0]
        R = _rot(s[:3])
        F, c = F @ R.T, (c - mid) @ R.T + mid + s[3:]
        if k > rounds * 0.7 and np.abs(s).max() < 1e-6:
            break
    return F, c


class _Target:
    """The surface around the damaged part, as points."""

    def __init__(self, part, mesh, centre, reach):
        near = np.linalg.norm(mesh.vertices - centre, axis=1) < reach
        f = mesh.faces[near[mesh.faces].all(1)]
        if len(f) < 20:
            raise PartError("There is too little left here to match the copy to")
        self.q, self.qn = _samples(mesh.vertices, f, 0.09)
        self.tree = cKDTree(self.q)
        p, pn = _samples(part.v, part.f, 0.12, 1)
        if len(p) > 9000:
            k = np.random.default_rng(2).choice(len(p), 9000, replace=False)
            p, pn = p[k], pn[k]
        self.p, self.pn = p, pn
        self.bottom = float(part.v[:, 2].min())

    def fine(self, F, c, start=0.4):
        return _settle(self.p, self.pn, self.q, self.qn, self.tree, F, c, 60, start, 0.06)

    def judge(self, F, c) -> Placed:
        x, n, e, ok = _pairs(self.p, self.pn, self.q, self.qn, self.tree, F, c, 0.08, 0.2)
        if len(x) < 25:
            return Placed(F, c, 1.0, 0.0)
        # what is left of the old part: the points beside the copy, above its lower edge
        z = (self.q - c) @ F.T
        d, i = cKDTree(self.p).query(z, distance_upper_bound=1.0)
        old = np.isfinite(d) & (z[:, 2] > self.bottom + 0.5)
        on = np.zeros(len(z), bool)
        on[old] = np.abs(((z[old] - self.p[i[old]]) * self.pn[i[old]]).sum(1)) < 0.08
        # do the remains hold the copy in every direction?
        top = x - c
        rad = max(float(np.sqrt(np.mean(np.sum((x - x.mean(0)) ** 2, 1)))), 0.5)
        J = np.hstack([np.cross(top - top.mean(0), n) / rad, n])
        w, V = np.linalg.eigh(J.T @ J / len(J))
        loose = ""
        if w[0] < 0.008:
            loose = "turn" if np.linalg.norm(V[:3, 0]) > np.linalg.norm(V[3:, 0]) else "slide"
        return Placed(F, c, float(np.sqrt(np.mean(e ** 2))), float(ok.mean()),
                      covered=float(on.sum() / max(old.sum(), 1)), loose=loose)


def place_part(part: Part, mesh: Mesh, click, F0, progress=lambda t: None) -> Placed:
    """Match the copy to the damaged part that was clicked. ``F0``: the copy's directions at its original
    place; every turn about the axis and leaning up to about 35 degrees is tried."""
    click = np.asarray(click, float)
    t = _Target(part, mesh, click, part.size + 2.0)
    rng = np.random.default_rng(5)
    # the surface at several places around the click, so that a bent flap does not mislead
    near = np.flatnonzero(np.linalg.norm(t.q - click, axis=1) < 1.5)
    if not len(near):
        near = np.array([int(np.argmin(np.linalg.norm(t.q - click, axis=1)))])
    anchors = [int(np.argmin(np.linalg.norm(t.q - click, axis=1)))] + rng.choice(near, min(3, len(near)), replace=False).tolist()
    tilts = [np.eye(3)] + [_rot(np.radians(a) * np.array([np.cos(b), np.sin(b), 0]))
                           for a, k in ((14, 6), (28, 10)) for b in np.arange(k) * 2 * np.pi / k]
    spins = [_rot(np.radians(a) * np.array([0, 0, 1.0])) for a in range(0, 360, 15)]
    some = rng.choice(len(t.p), min(150, len(t.p)), replace=False)
    pick = rng.choice(len(t.p), min(500, len(t.p)), replace=False)
    ps, pns = t.p[some], t.pn[some]
    coarse = rng.choice(len(t.q), min(12000, len(t.q)), replace=False)
    tree, qn = cKDTree(t.q[coarse]), t.qn[coarse]
    found = []
    for T in tilts:
        for S in spins:
            F = S @ T @ F0
            for a in anchors:
                fit = pick[t.pn[pick] @ F @ t.qn[a] > 0.93][:12]
                if not len(fit):
                    continue
                cs = t.q[a] - t.p[fit] @ F
                x = (ps @ F)[None] + cs[:, None]
                d, i = tree.query(x.reshape(-1, 3), distance_upper_bound=0.7, workers=-1)
                hit = np.isfinite(d)
                good = np.zeros(len(d))
                n = np.tile(pns @ F, (len(cs), 1))
                good[hit] = (1 - d[hit] / 0.7) * ((n[hit] * qn[i[hit]]).sum(1) > 0.6)
                good = good.reshape(len(cs), -1).mean(1)
                k = int(np.argmax(good))
                found.append((float(good[k]), F, cs[k]))
    if not found:
        raise PartError("The copy does not fit here. Click on a part of the old wall that is not bent")
    progress("Fitting the copy")
    found.sort(key=lambda r: -r[0])
    few = rng.choice(len(t.p), min(700, len(t.p)), replace=False)

    def quality(F, c):
        x, _n, e, _ok = _pairs(t.p, t.pn, t.q, t.qn, t.tree, F, c, 0.15, 0.25)
        return float((1 - (e / 0.15) ** 2).sum()) / len(t.p)

    second = []
    for _s, F, c in found[:70]:
        F, c = _settle(t.p[few], t.pn[few], t.q, t.qn, t.tree, F, c, 14, 0.7, 0.15)
        second.append((quality(F, c), F, c))
    second.sort(key=lambda r: -r[0])
    fits, tried = [], []

    def add(F, c, start=0.4):
        F, c = t.fine(F, c, start)
        seat = t.judge(F, c)
        fits.append((quality(F, c) + 0.6 * seat.covered, seat))

    for _s, F, c in second:
        if any(np.abs(F - G).max() < 0.03 and np.linalg.norm(c - g) < 0.1 for G, g in tried):
            continue
        tried.append((F, c))
        add(F, c)
        if len(tried) == 5:
            break
    # with little left of its ends, a body fits at many heights: compare them
    first = max(fits, key=lambda r: r[0])[1]
    for z in (-1.5, -1.2, -0.9, -0.6, -0.3, 0.3, 0.6, 0.9, 1.2, 1.5):
        add(first.F, first.centre + z * first.F[2], 0.2)
    score, out = max(fits, key=lambda r: r[0])
    if not out.loose and any(s > score - 0.015 and abs((o.centre - out.centre) @ out.F[2]) > 0.1 and
                             np.abs(o.F - out.F).max() < 0.05 for s, o in fits):
        out.loose = "slide"
    if out.match < 0.05:
        raise PartError("The copy does not fit here. Click on a part of the old wall that is not bent")
    return out


def fit_again(part: Part, mesh: Mesh, seat: Seat) -> Placed:
    """Settle the copy from where it is now (after it was moved by hand)."""
    t = _Target(part, mesh, seat.centre + part.v.mean(0) @ seat.F, part.size + 1.0)
    return t.judge(*t.fine(seat.F, seat.centre, 0.5))


def directions(F0, out):
    """The copy's directions turned so that its axis points to ``out`` (when it lay in another model)."""
    return F0 @ _between(F0[2], out).T


# ------------------------------------------------------------------ replacing
def replace_part(mesh: Mesh, part: Part, seat: Seat, join=True, progress=lambda t: None) -> tuple[Mesh, dict]:
    """Take the remains of the old part away and put the copy there. The given mesh is not changed."""
    from .fuse import fuse_pair
    from .repair import remove_dangling_faces

    zb, height = float(part.v[:, 2].min()), float(np.ptp(part.v[:, 2]))
    p, pn = _samples(part.v, part.f, 0.1, 1)
    tree = cKDTree(p)
    z = (mesh.vertices - seat.centre) @ seat.F.T
    lo, hi = part.v.min(0) - 2.5, part.v.max(0) + 2.5
    box = ((z > lo) & (z < hi)).all(1)
    near = np.flatnonzero(box[mesh.faces].any(1))
    if not len(near):
        raise PartError("The copy is not on this model")
    c = z[mesh.faces[near]].mean(1)
    d, i = tree.query(c)
    s = ((c - p[i]) * pn[i]).sum(1)
    old = (d < 0.3) | ((s < 0) & (c[:, 2] > zb) & (d < 0.6 * max(np.ptp(part.v[:, :2], axis=0))))
    gone = np.zeros(mesh.n_faces, bool)
    gone[near[old]] = True
    # torn pieces that were held only by the old part
    rest = np.flatnonzero(~gone)
    lab = _labels(mesh.faces[rest], mesh.n_vertices)
    first = np.unique(lab)
    whole = connected_components(coo_matrix((np.ones(2 * mesh.n_faces), (np.append(mesh.faces[:, 0], mesh.faces[:, 1]),
                                                                         np.append(mesh.faces[:, 1], mesh.faces[:, 2]))),
                                            shape=(mesh.n_vertices,) * 2), directed=False)[1][mesh.faces[:, 0]]
    touched = np.unique(whole[gone])
    count = np.bincount(lab)
    for k in first:
        if count[k] > 0.2 * len(rest):
            continue
        g = rest[lab == k]
        zz = z[mesh.faces[g]].reshape(-1, 3)
        if whole[g[0]] in touched and ((zz > lo) & (zz < hi)).all() and zz[:, 2].max() > zb and tree.query(zz)[0].max() < 2.5:
            gone[g] = True
    base = remove_dangling_faces(mesh.remove_faces(gone))
    if not base.n_faces:
        raise PartError("Nothing of the model would be left")
    colors = part.colors
    if mesh.colors is None:
        colors = None
    elif colors is None:
        colors = np.tile(np.array([[200, 200, 205]], np.uint8), (len(part.v), 1))
    new = Mesh(part.v @ seat.F + seat.centre, part.f, colors)
    from .model_builder import boundary_loops

    if join and boundary_loops(new.faces):
        # the end of the copy that would stand below the gum
        v = base.vertices
        around = np.linalg.norm(v - new.vertices.mean(0), axis=1) < part.size + 2
        g = base.faces[around[base.faces].all(1)]
        if len(g):
            q, qn = _samples(v, g, 0.12)
            cen = new.face_centroids()
            dd, ii = cKDTree(q).query(cen)
            under = (((cen - q[ii]) * qn[ii]).sum(1) < -0.02) & (dd < 2.0) & (part.v[part.f][:, :, 2].mean(1) < zb + 0.5 * height)
            if under.any() and not under.all():
                cut = new.remove_faces(under)
                lab = _labels(cut.faces, cut.n_vertices)
                cut = cut.keep_faces(lab == np.bincount(lab).argmax())
                new = remove_dangling_faces(cut)
    joined = 0
    if join:
        progress("Joining the copy")
        out, joined = fuse_pair(base, new, 1.2, progress)
    if joined:  # small openings left along the seam; what was open before stays open
        from .repair import fill_holes

        was = [mesh.vertices[lp] for lp in boundary_loops(mesh.faces)]
        was = cKDTree(np.vstack(was)) if was else None
        rim = cKDTree(np.vstack([new.vertices[lp] for lp in boundary_loops(new.faces)]))
        for _ in range(2):
            left = []
            for lp in boundary_loops(out.faces):
                q = out.vertices[lp]
                if rim.query(q)[0].min() < 1.5 and (was is None or (was.query(q)[0] < 1e-6).mean() < 0.5):
                    left.append(lp)
            if not left:
                break
            out = fill_holes(out, only=left)[0]
    if not joined:
        out = merge_meshes([base, new])
    return out, {"joined": bool(joined), "removed": int(gone.sum())}
