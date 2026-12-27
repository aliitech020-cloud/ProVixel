"""Replace the damaged wall of a round hole by an exact cylinder with square (sharp) edges.

The model is cut exactly along the cylinder, everything inside belonging to the old wall is removed,
and a new wall is built between the two clean circular edges."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .mesh import Mesh

SIDES = 72
SHARP = 0.03  # mm: width of the narrow bands next to the edges, so that they look square, not rounded


class HoleError(Exception):
    pass


@dataclass
class Hole:
    centre: np.ndarray  # a point on the axis, level with the clicked place
    axis: np.ndarray
    radius: float


def _unit(d):
    d = np.asarray(d, float)
    return d / (np.linalg.norm(d) or 1.0)


def frame(axis):
    """Rows: two directions across the axis and the axis."""
    a = _unit(axis)
    x = _unit(np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.8 else [0, 1.0, 0]))
    return np.array([x, np.cross(a, x), a])


# ------------------------------------------------------------------ finding the hole
def _outward(mesh):
    from .model_builder import boundary_loops, signed_volume

    if len(boundary_loops(mesh.faces)) and abs(signed_volume(mesh.vertices, mesh.faces)) < 1e-6:
        return 1.0
    return -1.0 if signed_volume(mesh.vertices - mesh.vertices.mean(0), mesh.faces) < 0 else 1.0


def find_hole(mesh: Mesh, click, axis=None, reach: float = 5.0) -> Hole | None:
    """The round hole whose wall or edge was clicked. ``axis``: known direction (only look for the centre).
    Read from the triangles as they are and with their directions evened out (ragged walls)."""
    found = [f for f in (_find(mesh, click, axis, reach, k) for k in (0, 3, 10)) if f is not None]
    return max(found, key=lambda x: x[0])[1] if found else None


def _even(f, n, w, rounds):
    """Average the directions of triangles over their surroundings."""
    ids, inv = np.unique(f, return_inverse=True)
    inv = inv.reshape(-1, 3)
    for _ in range(rounds):
        s = np.zeros((len(ids), 3))
        for k in range(3):
            np.add.at(s, inv[:, k], n * w[:, None])
        n = s[inv].sum(1)
        n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-15)
    return n


def _find(mesh, click, axis, reach, rounds):
    click = np.asarray(click, float)
    c = mesh.face_centroids()
    t = mesh.vertices[mesh.faces]
    # large triangles count when any corner is near
    near = np.minimum(np.linalg.norm(c - click, axis=1), np.linalg.norm(t - click, axis=2).min(1)) < reach
    ids = np.flatnonzero(near)
    if len(ids) < 6:
        return None
    n = mesh.face_normals()[ids] * _outward(mesh)
    p, t = c[ids], t[ids]
    w = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2
    if rounds:
        n = _even(mesh.faces[ids], n, w, rounds)
    ok = w > 1e-7
    p, n, w, t = p[ok], n[ok], np.minimum(w[ok], 0.3), t[ok]
    rng = np.random.default_rng(3)
    prob = np.sqrt(w) / np.sqrt(w).sum()
    fixed = None if axis is None else _unit(axis)
    if len(p) > 6000:
        s = rng.choice(len(p), 6000, p=prob, replace=False)
        p, n, w, t = p[s], n[s], w[s], t[s]
        prob = np.sqrt(w) / np.sqrt(w).sum()

    def judge(a, o):
        d = p - o
        r = d - np.outer(d @ a, a)
        dist = np.linalg.norm(r, axis=1)
        na = n @ a
        side = n - np.outer(na, a)
        sl = np.linalg.norm(side, axis=1)
        off = np.abs(np.einsum("ij,j->i", np.cross(r, side), a)) / np.maximum(sl, 1e-9)
        facing = np.einsum("ij,ij->i", r, side) < 0
        use = (sl > 0.45) & facing & (off < 0.12) & (dist > 0.25) & (dist < 5.0)
        rc = click - o
        rc = np.linalg.norm(rc - (rc @ a) * a)
        use &= np.abs(dist - rc) < 1.2
        return use, dist, sl

    def score(a, o):
        use, dist, sl = judge(a, o)
        if use.sum() < 5:
            return 0.0
        F = frame(a)
        q = (p[use] - o) @ F[:2].T
        sec = ((np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
        # wall triangles of one radius count most
        wall = sl[use] > 0.97
        rad = np.median(dist[use][wall]) if wall.sum() > 4 else np.median(dist[use])
        val = np.where(wall & (np.abs(dist[use] - rad) < 0.08), 1.0, 0.25) * np.sqrt(w[use])
        got = np.bincount(sec, val, minlength=24)
        return float(np.sqrt(np.minimum(got, np.percentile(got, 75) + 1e-9)).sum() * (got > 0).mean())

    best = (0.0, None, None)
    i, j = rng.choice(len(p), 1500, p=prob), rng.choice(len(p), 1500, p=prob)
    for k, m in zip(i, j):
        a = fixed
        if a is None:
            a = np.cross(n[k], n[m])
            if np.linalg.norm(a) < 0.35:
                continue
            a = _unit(a)
        F = frame(a)
        A = np.stack([F[:2] @ n[k], -(F[:2] @ n[m])], 1)
        if abs(np.linalg.det(A)) < 0.2:
            continue
        s = np.linalg.solve(A, F[:2] @ (p[m] - p[k]))
        if s.min() < 0.25 or s.max() > 5.0:  # both normals point to the axis
            continue
        o = p[k] + s[0] * n[k]
        q = score(a, o)
        if q > best[0]:
            best = (q, a, o)
    _, a, o = best
    if a is None:
        return None
    for _ in range(3):
        use, dist, sl = judge(a, o)
        F = frame(a)
        wall = use & (sl > 0.97)
        q = (p[wall] - o) @ F[:2].T
        sec = np.unique(((np.arctan2(q[:, 1], q[:, 0]) + np.pi) / (2 * np.pi) * 24).astype(int)) if wall.any() else []
        if len(sec) >= 8:
            rad = np.median(dist[wall])
            pts = t[wall & (np.abs(dist - rad) < 0.2)].reshape(-1, 3)

            def res(x):
                b = a if fixed is not None else _unit(a + x[2] * F[0] + x[3] * F[1])
                d = pts - (o + x[0] * F[0] + x[1] * F[1])
                return np.linalg.norm(np.cross(d, b), axis=1) - x[4]

            x = least_squares(res, [0, 0, 0, 0, rad], loss="soft_l1", f_scale=0.02).x
        else:
            pu, nu = p[use], n[use]

            def res(x):
                b = a if fixed is not None else _unit(a + x[2] * F[0] + x[3] * F[1])
                m = np.cross(nu, b)
                m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
                return np.append(np.einsum("ij,ij->i", pu - (o + x[0] * F[0] + x[1] * F[1]), m), 0.05 * x[2:4])

            x = least_squares(res, [0, 0, 0, 0, 0], loss="soft_l1", f_scale=0.03).x
        if np.abs(x[:4]).max() > 1.0:
            break
        o = o + x[0] * F[0] + x[1] * F[1]
        if fixed is None:
            a = _unit(a + x[2] * F[0] + x[3] * F[1])
    use, dist, sl = judge(a, o)
    if use.sum() < 5:
        return None
    # how many places all round the wall have points at one distance: independent of the directions
    F = frame(a)
    pts = t.reshape(-1, 3) - o
    q = pts @ F[:2].T
    rad = np.median(dist[use & (sl > 0.9)]) if (use & (sl > 0.9)).any() else np.median(dist[use])
    on = np.abs(np.linalg.norm(q, axis=1) - rad) < 0.15
    z = np.clip(((pts @ a) + 4) / 0.4, 0, 19).astype(int)[on]
    sec = ((np.arctan2(q[on, 1], q[on, 0]) + np.pi) / (2 * np.pi) * 36).astype(int) % 36
    value = len(np.unique(sec * 20 + z)) / rad
    wall = use & (sl > 0.97)
    o = o + ((click - o) @ a) * a
    return value, Hole(o, a, float(np.median(dist[wall] if wall.sum() > 4 else dist[use])))


# ------------------------------------------------------------------ cutting
def _axis_range(q):
    """Smallest and largest distance of triangles (m, 3, 2) from the origin."""
    d = np.linalg.norm(q, axis=2)
    lo = d.min(1)
    for i in range(3):
        a, b = q[:, i], q[:, (i + 1) % 3]
        e = b - a
        s = np.clip(-(a * e).sum(1) / np.maximum((e * e).sum(1), 1e-15), 0, 1)
        lo = np.minimum(lo, np.linalg.norm(a + s[:, None] * e, axis=1))
    c = np.stack([q[:, i, 0] * q[:, (i + 1) % 3, 1] - q[:, i, 1] * q[:, (i + 1) % 3, 0] for i in range(3)], 1)
    lo[(c > 0).all(1) | (c < 0).all(1)] = 0.0
    return lo, d.max(1)


def _refine(v, col, f, radius, h):
    """Split triangles near the cylinder until their edges are shorter than ``h``."""
    for _ in range(14):
        lo, hi = _axis_range(v[f][:, :, :2])
        e = np.sort(np.stack([f, np.roll(f, -1, 1)], 2), 2)  # (m, 3, 2)
        ln = np.linalg.norm(v[e[:, :, 0]] - v[e[:, :, 1]], axis=2)
        touch = (lo < radius + h) & (hi > radius - h)
        # along the axis longer edges do no harm
        across = np.linalg.norm(v[e[:, :, 0], :2] - v[e[:, :, 1], :2], axis=2)
        mark = touch[:, None] & (across > h) & (ln >= ln.max(1, keepdims=True) - 1e-12)
        if not mark.any():
            break
        key = e[:, :, 0].astype(np.int64) * len(v) + e[:, :, 1]
        cut = np.unique(key[mark])
        mid = len(v) + np.arange(len(cut))
        a, b = cut // len(v), cut % len(v)
        at = np.minimum(np.searchsorted(cut, key), len(cut) - 1)
        m = np.where(cut[at] == key, mid[at], -1)
        v = np.vstack([v, (v[a] + v[b]) / 2])
        if col is not None:
            col = np.vstack([col, (col[a] + col[b]) / 2])
        keep = (m < 0).all(1)
        new = []
        for t, k in zip(f[~keep].tolist(), m[~keep].tolist()):
            new += _split(t, k)
        f = np.vstack([f[keep], np.array(new, dtype=f.dtype)])
    return v, col, f


def _split(t, k):
    n = sum(x >= 0 for x in k)
    if n == 3:
        return [(t[0], k[0], k[2]), (k[0], t[1], k[1]), (k[2], k[1], t[2]), tuple(k)]
    while not (k[0] >= 0 and k[2] < 0):
        t, k = t[1:] + t[:1], k[1:] + k[:1]
    if n == 1:
        return [(t[0], k[0], t[2]), (k[0], t[1], t[2])]
    return [(t[0], k[0], t[2]), (k[0], k[1], t[2]), (k[0], t[1], k[1])]


def _cut(v, col, f, radius, h, snap_to=0.12):
    """Split the triangles along the cylinder. Returns (v, colours, f, inside mask, on-cylinder mask)."""
    r = np.linalg.norm(v[:, :2], axis=1)
    snap = np.abs(r - radius) < snap_to * h
    v = v.copy()
    v[snap, :2] *= (radius / r[snap])[:, None]
    s = np.where(snap, 0, np.sign(r - radius)).astype(int)
    cross = (s[f].min(1) < 0) & (s[f].max(1) > 0)
    pts, cols, at = [], [], {}
    n0 = len(v)

    def meet(a, b):
        k = (a, b) if a < b else (b, a)
        if k not in at:
            p, d = v[k[0]], v[k[1]] - v[k[0]]
            A, B, C = d[:2] @ d[:2], p[:2] @ d[:2], p[:2] @ p[:2] - radius ** 2
            root = np.sqrt(max(B * B - A * C, 0.0))
            x = next((x for x in ((-B - root) / A, (-B + root) / A) if 0 <= x <= 1), 0.5)
            q = p + x * d
            q[:2] *= radius / np.linalg.norm(q[:2])
            at[k] = n0 + len(pts)
            pts.append(q)
            if col is not None:
                cols.append(col[k[0]] + x * (col[k[1]] - col[k[0]]))
        return at[k]

    new, new_in = [], []
    for t in f[cross].tolist():
        sides = {1: [], -1: []}
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            if s[a] >= 0:
                sides[1].append(a)
            if s[a] <= 0:
                sides[-1].append(a)
            if s[a] * s[b] < 0:
                x = meet(a, b)
                sides[1].append(x)
                sides[-1].append(x)
        for sg, poly in sides.items():
            for i in range(1, len(poly) - 1):
                new.append((poly[0], poly[i], poly[i + 1]))
                new_in.append(sg < 0)
    rest = f[~cross]
    flat = (s[rest] == 0).all(1)  # all corners on the cylinder: part of the wall
    inside = np.concatenate([(s[rest].min(1) < 0) | flat, np.array(new_in, bool)])
    f = np.vstack([rest, np.array(new, dtype=f.dtype).reshape(-1, 3)])
    if pts:
        v = np.vstack([v, pts])
        if col is not None:
            col = np.vstack([col, cols])
    on = np.concatenate([snap, np.ones(len(pts), bool)])
    return v, col, f, inside, on


def _open(f):
    from .model_builder import boundary_loops

    return boundary_loops(f) if len(f) else []


def _turns(q):
    a = np.arctan2(q[:, 1], q[:, 0])
    d = (np.roll(a, -1) - a + np.pi) % (2 * np.pi) - np.pi
    return d.sum() / (2 * np.pi), np.abs(d).sum() / (2 * np.pi)


def _zip(la, ta, lb, tb):
    """Triangles between two rings given as (vertex ids, angles rising within one turn)."""
    out, i, j, n, m = [], 0, 0, len(la), len(lb)
    ta, tb = np.append(ta, ta[0] + 2 * np.pi), np.append(tb, tb[0] + 2 * np.pi)
    while i < n or j < m:
        if j == m or (i < n and ta[i + 1] <= tb[j + 1]):
            out.append((la[i], la[(i + 1) % n], lb[j % m]))
            i += 1
        else:
            out.append((la[i % n], lb[(j + 1) % m], lb[j]))
            j += 1
    return out


class _Work:
    """The part of the model around the hole, in the hole's own directions."""

    def __init__(self, mesh, hole, max_radius):
        self.mesh = mesh
        self.sign = _outward(mesh)
        self.F = frame(hole.axis)
        self.centre = hole.centre
        v = (mesh.vertices - hole.centre) @ self.F.T
        lo, _ = _axis_range(v[mesh.faces][:, :, :2])
        near = lo < max_radius + 0.6
        vm = np.zeros(len(v), bool)
        vm[mesh.faces[near].ravel()] = True
        self.near = vm[mesh.faces].any(1)  # and one more ring, whose outer edges stay as they are
        self.used, inv = np.unique(mesh.faces[self.near], return_inverse=True)
        self.v = v[self.used]
        self.f = inv.reshape(-1, 3)
        if self.sign < 0:
            self.f = self.f[:, ::-1]
        self.col = None if mesh.colors is None else mesh.colors[self.used].astype(float)
        self.old_edges = self._edge_set(self.f)

    @staticmethod
    def _edge_set(f):
        return {frozenset(e) for lp in _open(f) for e in zip(lp, lp[1:] + lp[:1])}

    def build(self, radius):
        """(v, colours, faces) with the new wall; HoleError when the old wall is not gone at this radius."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        h = 2 * np.pi * radius / SIDES
        v, col, f = _refine(self.v, self.col, self.f, radius, h)
        v, col, f, _in, _on = _cut(v, col, f, radius + SHARP, h, 0.05)
        v, col, f, inside, on = _cut(v, col, f, radius, h)
        rims = []
        for lp in _open(f[~inside]):
            lp = np.array(lp)
            turn, path = _turns(v[lp])
            if on[lp].all() and abs(abs(turn) - 1) < 0.1 and path < 1.06:
                rims.append((float(v[lp, 2].mean()), 1 if turn > 0 else -1, lp))
        rims.sort(key=lambda x: x[0])
        # material lies between a surface facing down (its edge runs one way) and one facing up
        pairs = [(a, b) for a, b in zip(rims, rims[1:]) if a[1] > 0 > b[1]]
        g = f[inside]
        e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]]])
        lab = connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2),
                                   directed=False)[1]
        if pairs:
            def far(pr):
                return max(v[pr[0][2], 2].min() - 0.0, 0.0 - v[pr[1][2], 2].max(), 0.0)

            low, high = min(pairs, key=lambda pr: (round(far(pr), 2), abs(pr[0][0] + pr[1][0])))
            chosen = [low, high]
            # a floor inside the hole: it does not go through and must not be opened
            axis_dist = _axis_range(v[g][:, :, :2])[0] if len(g) else np.zeros(0)
            deep = []
            for rim in chosen:
                own = np.isin(lab[g[:, 0]], np.unique(lab[rim[2]])) if len(g) else np.zeros(0, bool)
                if own.any() and axis_dist[own].min() < 0.2 * radius:
                    deep.append((float(np.abs(v[g[own]][:, :, 2] - rim[0]).max()), rim))
            if deep:
                chosen = [max(deep, key=lambda x: x[0])[1]]
        else:
            if not rims:
                raise HoleError("The edge of the surface around the hole is not clean at this diameter")
            chosen = [min(rims, key=lambda x: abs(x[0]))]
        gone = np.isin(lab, np.unique(np.concatenate([lab[r[2]] for r in chosen])))
        drop = np.zeros(len(f), bool)
        drop[np.flatnonzero(inside)] = gone[g[:, 0]]
        zl = min(v[r[2], 2].min() for r in chosen)
        zh = max(v[r[2], 2].max() for r in chosen)
        if len(chosen) == 2:  # loose scraps of the old wall
            z = v[f][:, :, 2]
            drop |= inside & (z.min(1) >= zl) & (z.max(1) <= zh)
        old_z = v[f[drop]][:, :, 2] if drop.any() else np.zeros((1, 3))
        floor = None
        if len(chosen) == 1:  # a blind hole (rebuild its floor too) or a single sheet (tube open below)
            rim = chosen[0]
            down = -1.0 if rim[1] < 0 else 1.0
            z0 = float(rim[0])
            depth = float((down * (old_z - z0)).max())
            q = _axis_range(v[f[drop]][:, :, :2])[0] if drop.any() else np.ones(1)
            floor = bool(q.min() < 0.2 * radius)
            if floor and depth < 0.4:  # smaller than the hole: only its floor is touched
                raise HoleError("This cylinder does not reach the wall of the hole")
            z1 = z0 + down * max(depth, 0.5)
            if down * (z1 - v[rim[2], 2]).min() < 0.1:
                raise HoleError("This hole is too shallow for a wall")
        f = f[~drop]
        rim_edges = {frozenset(x) for r in chosen for x in zip(r[2].tolist(), np.roll(r[2], -1).tolist())}
        extra = self._edge_set(f) - rim_edges
        if any(on[list(x)].any() for x in extra) or any(
                np.linalg.norm(v[list(x), :2], axis=1).min() < radius + 0.3 and zl - 0.1 < v[list(x), 2].mean() < zh + 0.1
                for x in extra - self.old_edges):
            raise HoleError("Parts of the old wall are still outside this diameter")

        ang = np.arange(SIDES) * 2 * np.pi / SIDES
        ring_xy = radius * np.column_stack([np.cos(ang), np.sin(ang)])

        def ordered(lp, turn):
            lp = lp if turn > 0 else lp[::-1]
            a = np.arctan2(v[lp, 1], v[lp, 0]) % (2 * np.pi)
            k = int(np.argmin(a))
            lp, a = np.roll(lp, -k), np.roll(a, -k)
            return lp, np.maximum.accumulate(a)

        if len(chosen) == 2:
            bottom, top = ordered(chosen[0][2], chosen[0][1]), ordered(chosen[1][2], chosen[1][1])
        else:
            one = ordered(chosen[0][2], chosen[0][1])
            base = len(v)
            v = np.vstack([v, np.column_stack([ring_xy, np.full(SIDES, z1)])])
            if col is not None:
                col = np.vstack([col, np.tile(col[one[0]].mean(0), (SIDES, 1))])
            end = (np.arange(base, base + SIDES), ang)
            bottom, top = (end, one) if down < 0 else (one, end)
        zb = np.interp(ang, bottom[1], v[bottom[0], 2], period=2 * np.pi)
        zt = np.interp(ang, top[1], v[top[0], 2], period=2 * np.pi)
        if (zt - zb).min() < 0.02:
            raise HoleError("The two surfaces meet at this diameter; there is no room for a wall")
        rows = int(np.clip(round(float((zt - zb).mean()) / (3 * h)), 1, 60))
        low, tall = zb + 0.0, zt - zb
        edge = np.minimum(SHARP, tall / 4)
        levels = [low + edge] + [low + tall * k / rows for k in range(1, rows)] + [zt - edge]
        rings, base = [bottom], len(v)
        add = [np.column_stack([ring_xy, z]) for z in levels]
        for k in range(len(add)):
            rings.append((np.arange(base + k * SIDES, base + (k + 1) * SIDES), ang))
        rings.append(top)
        wall = []
        for a, b in zip(rings, rings[1:]):
            wall += _zip(a[0], a[1], b[0], b[1])
        v = np.vstack([v] + add)
        if col is not None:
            col = np.vstack([col, np.tile(col[np.concatenate([bottom[0], top[0]])].mean(0), (len(add) * SIDES, 1))])
        wall = np.array(wall)[:, ::-1]  # facing the axis
        if len(chosen) == 1 and floor:
            v = np.vstack([v, [[0, 0, z1]]])
            if col is not None:
                col = np.vstack([col, col[-1:]])
            i = end[0]
            cap = np.column_stack([i, np.roll(i, -1), np.full(SIDES, len(v) - 1)])
            wall = np.vstack([wall, cap if down < 0 else cap[:, ::-1]])
        self.info = {"radius": radius, "through": len(chosen) == 2, "height": float((zt - zb).mean())}
        return v, col, np.vstack([f, wall])

    def put_back(self, v, col, f):
        n = len(self.used)
        if self.sign < 0:
            f = f[:, ::-1]
        m = self.mesh
        world = v @ self.F + self.centre
        ids = np.concatenate([self.used, m.n_vertices + np.arange(len(v) - n)])
        allv = np.vstack([m.vertices, world[n:]])
        moved = np.linalg.norm(v[:n] - self.v, axis=1) > 0
        allv[self.used[moved]] = world[:n][moved]
        colors = None
        if m.colors is not None:
            colors = np.vstack([m.colors, np.clip(np.round(col[n:]), 0, 255).astype(m.colors.dtype)])
        out = Mesh(allv, np.vstack([m.faces[~self.near], ids[f]]), colors)
        return out.keep_faces(np.ones(out.n_faces, bool))


def make_perfect(mesh: Mesh, hole: Hole) -> tuple[Mesh, dict]:
    """Replace the wall of ``hole`` by an exact cylinder of its radius. Raises HoleError."""
    w = _Work(mesh, hole, hole.radius)
    out = w.put_back(*w.build(hole.radius))
    return out, w.info


def smallest_clean_radius(mesh: Mesh, hole: Hole, more: float = 1.2, step: float = 0.05) -> float | None:
    """The smallest radius, from the hole's own upwards, at which nothing of the old wall is left."""
    from .heal import folded_faces, intersecting_faces

    start = max(hole.radius - 0.1, 0.2)
    w = _Work(mesh, hole, start + more)
    first = None
    for r in np.arange(start, start + more, step):
        try:
            v, _c, f = w.build(float(r))
        except HoleError:
            continue
        first = float(r) if first is None else first
        q = np.linalg.norm(v[f].mean(1)[:, :2], axis=1)
        part = Mesh(v, f[q < r + 0.8])
        if not len(folded_faces(part)) and not len(intersecting_faces(part)):
            return round(float(r), 3)
    return None if first is None else round(first, 3)
