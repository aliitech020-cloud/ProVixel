"""Replace the damaged wall of a round hole by an exact cylinder with square (sharp) edges.

The model is cut exactly along the cylinder, everything inside belonging to the old wall is removed,
and a new wall is built between the two clean circular edges."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .mesh import Mesh
from .model_builder import open_edges, trace_loops

SIDES = 72
REACH = 8.0  # mm along the axis that belong to one hole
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
    for _ in range(60):  # large flat triangles need many steps; one left whole would lie across the hole
        lo, hi = _axis_range(v[f][:, :, :2])
        e = np.sort(np.stack([f, np.roll(f, -1, 1)], 2), 2)  # (m, 3, 2)
        touch = (lo < radius + h) & (hi > radius - h)
        # along the axis longer edges do no harm
        across = np.linalg.norm(v[e[:, :, 0], :2] - v[e[:, :, 1], :2], axis=2)
        mark = touch[:, None] & (across > h) & (across >= across.max(1, keepdims=True) - 1e-12)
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


def _ordered(v, lp, turn):
    """A round edge as (vertex ids, angles) with rising angles, starting near angle 0."""
    lp = lp if turn > 0 else lp[::-1]
    a = np.arctan2(v[lp, 1], v[lp, 0]) % (2 * np.pi)
    k = int(np.argmin(a))
    return np.roll(lp, -k), np.maximum.accumulate(np.roll(a, -k))


def _columns(radius):
    ang = np.arange(SIDES) * 2 * np.pi / SIDES
    return ang, radius * np.column_stack([np.cos(ang), np.sin(ang)])


def _ring(v, col, radius, z, like):
    """Add an exact circle at height ``z``: (v, colours, (ids, angles))."""
    ang, xy = _columns(radius)
    n = len(v)
    v = np.vstack([v, np.column_stack([xy, np.full(SIDES, z)])])
    if col is not None:
        col = np.vstack([col, np.tile(col[like].mean(0), (SIDES, 1))])
    return v, col, (np.arange(n, n + SIDES), ang)


def _floor(v, col, ids, z, down):
    v = np.vstack([v, [[0, 0, z]]])
    if col is not None:
        col = np.vstack([col, col[-1:]])
    cap = np.column_stack([ids, np.roll(ids, -1), np.full(len(ids), len(v) - 1)])
    return v, col, cap if down < 0 else cap[:, ::-1]


def _wall(v, col, radius, bottom, top):
    """Exact cylinder wall between two round edges (vertex ids, rising angles), facing the axis."""
    h = 2 * np.pi * radius / SIDES
    ang, xy = _columns(radius)
    zb = np.interp(ang, bottom[1], v[bottom[0], 2], period=2 * np.pi)
    zt = np.interp(ang, top[1], v[top[0], 2], period=2 * np.pi)
    if (zt - zb).min() < 0.02:
        raise HoleError("The two surfaces meet at this diameter; there is no room for a wall")
    rows = int(np.clip(round(float((zt - zb).mean()) / (3 * h)), 1, 60))
    edge = np.minimum(SHARP, (zt - zb) / 4)
    levels = [zb + edge] + [zb + (zt - zb) * k / rows for k in range(1, rows)] + [zt - edge]
    n = len(v)
    rings = [bottom] + [(np.arange(n + k * SIDES, n + (k + 1) * SIDES), ang) for k in range(len(levels))] + [top]
    v = np.vstack([v] + [np.column_stack([xy, z]) for z in levels])
    if col is not None:
        col = np.vstack([col, np.tile(col[np.concatenate([bottom[0], top[0]])].mean(0), (len(levels) * SIDES, 1))])
    out = []
    for a, b in zip(rings, rings[1:]):
        out += _zip(a[0], a[1], b[0], b[1])
    return v, col, np.array(out)[:, ::-1], float((zt - zb).mean())


class _Track:
    """An open edge laid out flat: x = distance along the cylinder's circumference, z = height."""

    def __init__(self, v, lp, on, radius):
        self.loop, self.radius = lp, radius
        k = int(np.argmax(on[lp]))  # start on the cylinder
        lp = np.roll(lp, -k)
        a = np.arctan2(v[lp, 1], v[lp, 0])
        good = on[lp]
        # steps between points on the cylinder; excursions away from it count as one step
        idx = np.flatnonzero(good)
        step = (np.diff(np.append(a[idx], a[idx[0]])) + np.pi) % (2 * np.pi) - np.pi
        ends = np.append(idx[1:], len(lp))
        for j, (p, q) in enumerate(zip(idx, ends)):
            if q - p > 1 and np.linalg.norm(v[lp[p:q], :2], axis=1).max() < radius + 1.5:
                b = np.append(a[p:q], a[q % len(lp)])  # torn edge that follows the hole around
                step[j] = ((np.diff(b) + np.pi) % (2 * np.pi) - np.pi).sum()
        self.turn = int(np.round(step.sum() / (2 * np.pi)))
        self.runs = [lp[p + 1:q] for p, q in zip(idx, ends)]
        self.ids = lp[idx]
        self.x = radius * (a[idx[0]] + np.append(0, np.cumsum(step)[:-1]))
        self.z = v[self.ids, 2]
        self.step = step
        self.low, self.high = float(self.z.min()), float(self.z.max())
        self.level = float(self.z.mean())

    @classmethod
    def ring(cls, v, ids, radius, turn):
        return cls(v, ids if turn > 0 else ids[::-1], np.ones(len(v), bool), radius)

    def _forward_only(self):
        """Points where a torn edge runs backwards belong to the gaps, not to the new round edge."""
        s = self.x * self.turn
        k = int(np.argmin(s))  # start at the rearmost point
        total = 2 * np.pi * self.radius
        s = np.append(s[k:], s[:k] + total)
        order = np.append(np.arange(k, len(s)), np.arange(k))
        keep, last = [], -np.inf
        for i, x in enumerate(s):
            if x > last + 1e-7 and x < s[0] + total - 1e-7:
                keep.append(i)
                last = x
        if len(keep) == len(s) and k == 0:
            return
        ids, runs = self.ids[order], [self.runs[i] for i in order]
        new_runs = []
        for a, b in zip(keep, keep[1:] + [len(s)]):
            parts = []
            for i in range(a, b):
                parts += ([ids[i]] if i > a else []) + list(runs[i])
            new_runs.append(np.array(parts, dtype=np.int64))
        self.ids, self.runs = ids[keep], new_runs
        x = s[keep]
        self.x = x * self.turn
        self.step = np.diff(np.append(x, x[0] + total)) * self.turn / self.radius

    def close_gaps(self, v, col, h):
        """Replace the torn stretches by lines on the cylinder; returns the holes this leaves beside them."""
        if abs(self.turn) == 1:
            self._forward_only()
        ids, xs, holes = [], [], []
        n = len(self.ids)
        for j in range(n):
            a, b = int(self.ids[j]), int(self.ids[(j + 1) % n])
            ids.append(a)
            xs.append(self.x[j])
            run = self.runs[j]
            if not len(run):
                continue
            k = max(int(np.ceil(abs(self.step[j]) * self.radius / h)) - 1, 0)
            new = []
            if k or a != b:
                t = np.arange(1, k + 1) / (k + 1)
                ang = (self.x[j] / self.radius) + t * self.step[j]
                z = v[a, 2] + t * (v[b, 2] - v[a, 2])
                new = list(range(len(v), len(v) + k))
                if k:
                    v = np.vstack([v, np.column_stack([self.radius * np.cos(ang), self.radius * np.sin(ang), z])])
                    if col is not None:
                        col = np.vstack([col, np.tile((col[a] + col[b]) / 2, (k, 1))])
                ids += new
                xs += (ang * self.radius).tolist()
            hole = [a] + run.tolist() + ([b] if a != b else []) + new[::-1]
            if len(hole) >= 3:
                holes.append(hole)
        self.ids, self.x = np.array(ids), np.array(xs)
        self.z = v[self.ids, 2]
        return v, col, holes


def _bendable(border, new, tris, width):
    """Split the triangles of a flat patch that are wider than ``width``. Rolled up, a wide triangle would
    not follow the cylinder but lie across the hole."""
    p = np.vstack([border, new])
    n = len(border)
    for _ in range(60):
        e = np.sort(np.stack([tris, np.roll(tris, -1, 1)], 2), 2)
        wide = np.abs(p[e[:, :, 0], 0] - p[e[:, :, 1], 0])
        rim = (e[:, :, 1] < n) & ((e[:, :, 1] - e[:, :, 0] == 1) | (e[:, :, 1] - e[:, :, 0] == n - 1))
        wide[rim] = 0.0  # the border itself stays as it is
        mark = (wide > width) & (wide >= wide.max(1, keepdims=True) - 1e-12)
        if not mark.any():
            break
        key = e[:, :, 0] * len(p) + e[:, :, 1]
        cut = np.unique(key[mark])
        at = np.minimum(np.searchsorted(cut, key), len(cut) - 1)
        m = np.where(cut[at] == key, len(p) + at, -1)
        p = np.vstack([p, (p[cut // len(p)] + p[cut % len(p)]) / 2])
        keep = (m < 0).all(1)
        more = [t for a, k in zip(tris[~keep].tolist(), m[~keep].tolist()) for t in _split(a, k)]
        tris = np.vstack([tris[keep], np.array(more, dtype=np.int64)])
    return p[n:], tris


def _patch(v, col, radius, ids, flat):
    """Fill a closed line on the unrolled cylinder with wall. ``ids`` may name a vertex twice (at a seam)."""
    from .heal import patch_loop
    from .repair import _is_disk_patch, _patch_delaunay

    n = len(ids)
    if n < 3:
        return v, col, np.zeros((0, 3), dtype=np.int64)
    p = np.column_stack([flat, np.zeros(n)])
    got = None
    for constrained in (True, False):
        try:
            new, tris = _patch_delaunay(p, np.arange(n), constrained)
        except Exception:  # noqa: BLE001 - also "nothing returned"
            continue
        if _is_disk_patch(tris, np.arange(n)):
            got = new, tris
            break
    if got is None and n <= 700:
        got = patch_loop(p, refine=False)
    if got is None:
        c = p.mean(0)[None]
        got = c, np.column_stack([np.arange(n), np.roll(np.arange(n), -1), np.full(n, n)])
    new, tris = got
    tris = np.asarray(tris, dtype=np.int64).reshape(-1, 3)
    new, tris = _bendable(p[:, :2], np.asarray(new)[:, :2], tris, 3 * 2 * np.pi * radius / SIDES)
    # the patch must run against the direction of the edge it is joined to
    if any(((tris[:, i] == 0) & (tris[:, (i + 1) % 3] == 1)).any() for i in range(3)):
        tris = tris[:, ::-1]
    ang = new[:, 0] / radius
    m = len(v)
    v = np.vstack([v, np.column_stack([radius * np.cos(ang), radius * np.sin(ang), new[:, 1]])])
    if col is not None:
        col = np.vstack([col, np.tile(col[ids].mean(0), (len(new), 1))])
    tris = np.concatenate([ids, m + np.arange(len(new))])[tris]
    good = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    return v, col, tris[good]


def _between(v, col, radius, low, high):
    """Wall between a lower and an upper edge that go once around, however uneven they are."""
    if (np.diff(low.x) > -1e-9).all() and (np.diff(high.x) < 1e-9).all():
        try:
            return _wall(v, col, radius, _ordered(v, low.ids, 1), _ordered(v, high.ids, -1))
        except HoleError:
            pass
    # open the ring at the shortest line between both edges and fill it as one flat patch
    turn = 2 * np.pi * radius
    d = (low.x[:, None] - high.x[None, :] + turn / 2) % turn - turn / 2
    i, j = np.unravel_index(np.argmin(d ** 2 + (low.z[:, None] - high.z[None, :]) ** 2), d.shape)

    def cut_open(t, k, sign):
        ids = np.append(np.roll(t.ids, -k), t.ids[k])
        x = np.append(np.append(t.x[k:], t.x[:k] + sign * turn), t.x[k] + sign * turn)
        return ids, x, v[ids, 2]

    li, lx, lz = cut_open(low, i, 1)
    hi, hx, hz = cut_open(high, j, -1)
    hx = hx - hx[0] + lx[-1] - d[i, j]
    ids = np.concatenate([li, hi])
    flat = np.column_stack([np.concatenate([lx, hx]), np.concatenate([lz, hz])])
    v, col, w = _patch(v, col, radius, ids, flat)
    return v, col, w, float(high.z.mean() - low.z.mean())


class _Work:
    """The part of the model around the hole, in the hole's own directions."""

    def __init__(self, mesh, hole, max_radius, F=None):
        self.mesh = mesh
        self.sign = _outward(mesh)
        self.F = frame(hole.axis) if F is None else F
        self.centre = hole.centre
        v = (mesh.vertices - hole.centre) @ self.F.T
        lo, _ = _axis_range(v[mesh.faces][:, :, :2])
        near = lo < max_radius + 0.6
        vm = np.zeros(len(v), bool)
        vm[mesh.faces[near].ravel()] = True
        self.near = vm[mesh.faces].any(1)  # and one more ring, whose outer edges stay as they are
        faces = mesh.faces if self.sign > 0 else mesh.faces[:, ::-1]
        border = open_edges(faces).astype(np.int64)  # of the whole model: openings may reach out of this part
        self.used = np.unique(np.concatenate([faces[self.near].ravel(), border.ravel()]))
        self.v = v[self.used]
        self.f = np.searchsorted(self.used, faces[self.near])
        border = np.searchsorted(self.used, border)
        local = open_edges(self.f).astype(np.int64)
        big = 1 << 32
        self.cut_line = local[~np.isin(local[:, 0] * big + local[:, 1], border[:, 0] * big + border[:, 1])]
        self.beyond = border[~np.isin(border[:, 0] * big + border[:, 1], local[:, 0] * big + local[:, 1])]
        self.col = None if mesh.colors is None else mesh.colors[self.used].astype(float)
        self.old_edges = self._edge_set(self.f)

    def _open(self, f):
        """Open edges of the model as loops when its part around the hole consists of ``f``."""
        e = open_edges(f).astype(np.int64)
        big = 1 << 32
        e = e[~np.isin(e[:, 0] * big + e[:, 1], self.cut_line[:, 0] * big + self.cut_line[:, 1])]
        return trace_loops(np.vstack([e, self.beyond]))

    @staticmethod
    def _remains(v, f, inside, drop, lo, hi):
        """Something inside the cylinder between these heights would stay."""
        z = v[f[inside & ~drop]][:, :, 2]
        return bool(((z.min(1) < hi) & (z.max(1) > lo)).any()) if len(z) else False

    def _other_rim(self, v, f, on, radius, turn, level):
        """An open edge around the hole on its other side that ends a little before the cylinder."""
        best = None
        for lp in self._open(f):
            lp = np.array(lp)
            r = np.linalg.norm(v[lp, :2], axis=1)
            z = v[lp, 2]
            if on[lp].any() or r.min() < radius or r.max() > radius + 1.5 or np.abs(z).max() > REACH:
                continue
            if round(_turns(v[lp])[0]) != -turn or turn * (z - level).min() < 0.2:
                continue  # not around the hole, or not on the far side of the material
            if best is None or abs(z.mean() - level) < abs(v[best, 2].mean() - level):
                best = lp
        return best

    def _edge_set(self, f):
        return {frozenset(e) for lp in self._open(f) for e in zip(lp, lp[1:] + lp[:1])}

    def build(self, radius, through=None):
        """(v, colours, faces) with the new wall; HoleError when the old wall is not gone at this radius."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        h = 2 * np.pi * radius / SIDES
        v, col, f = _refine(self.v, self.col, self.f, radius, h)
        v, col, f, _in, _on = _cut(v, col, f, radius + SHARP, h, 0.05)
        v, col, f, inside, on = _cut(v, col, f, radius, h)
        rims = []
        for lp in self._open(f[~inside]):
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
            if deep and not through:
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
        if through and self._remains(v, f, inside, drop, *((zl - 2, zh + 2) if len(chosen) == 2 else (-REACH, REACH))):
            raise HoleError("A surface is still lying across the hole")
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
        if len(chosen) == 1 and not floor and self._other_rim(v, f, on, radius, chosen[0][1], z0) is not None:
            raise HoleError("The surface on the other side does not reach the hole")
        rim_edges = {frozenset(x) for r in chosen for x in zip(r[2].tolist(), np.roll(r[2], -1).tolist())}
        extra = self._edge_set(f) - rim_edges
        if any(on[list(x)].any() for x in extra) or any(
                np.linalg.norm(v[list(x), :2], axis=1).min() < radius + 0.3 and zl - 0.1 < v[list(x), 2].mean() < zh + 0.1
                for x in extra - self.old_edges):
            raise HoleError("Parts of the old wall are still outside this diameter")

        end = None
        if len(chosen) == 2:
            bottom, top = _ordered(v, chosen[0][2], chosen[0][1]), _ordered(v, chosen[1][2], chosen[1][1])
        else:
            one = _ordered(v, chosen[0][2], chosen[0][1])
            v, col, end = _ring(v, col, radius, z1, one[0])
            bottom, top = (end, one) if down < 0 else (one, end)
        v, col, wall, height = _wall(v, col, radius, bottom, top)
        if end is not None and floor:
            v, col, cap = _floor(v, col, end[0], z1, down)
            wall = np.vstack([wall, cap])
        self.info = {"radius": radius, "through": len(chosen) == 2, "height": height, "gaps": 0, "left": 0}
        return v, col, np.vstack([f, wall])

    def force(self, radius, through=None):
        """Like build(), but always cuts: where the surface around the hole is torn, thin, or the cylinder
        comes out at the side, the wall is built as far as there is material and the gaps next to it are
        closed."""
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        h = 2 * np.pi * radius / SIDES
        v, col, f = _refine(self.v, self.col, self.f, radius, h)
        v, col, f, _in, _on = _cut(v, col, f, radius + SHARP, h, 0.05)
        v, col, f, inside, on = _cut(v, col, f, radius, h)

        def pieces(g):
            e = np.concatenate([g[:, [0, 1]], g[:, [1, 2]]])
            return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2),
                                        directed=False)[1]

        # 1. which of the edges cut on the cylinder belong to this hole
        rims, others = [], []
        for lp in self._open(f[~inside]):
            lp = np.array(lp)
            if on[lp].sum() < 2:
                continue
            t = _Track(v, lp, on, radius)
            (rims if abs(t.turn) == 1 else others).append(t)
        rims.sort(key=lambda t: t.level)
        pairs = [(a, b) for a, b in zip(rims, rims[1:]) if a.turn > 0 > b.turn]
        g = f[inside]
        lab = pieces(g) if len(g) else np.zeros(len(v), int)
        dist = _axis_range(v[g][:, :, :2])[0] if len(g) else np.zeros(0)
        floor = None
        if pairs:
            chosen = list(min(pairs, key=lambda q: (round(max(q[0].low, -q[1].high, 0.0), 2),
                                                    abs(q[0].level + q[1].level))))
            deep = []
            for t in chosen:
                own = np.isin(lab[g[:, 0]], np.unique(lab[t.loop[on[t.loop]]])) if len(g) else np.zeros(0, bool)
                if own.any() and dist[own].min() < 0.2 * radius:
                    deep.append((float(np.abs(v[g[own]][:, :, 2] - t.level).max()), t))
            if deep and not through:
                if max(deep, key=lambda x: x[0])[0] < 0.4:
                    raise HoleError("This cylinder only touches the floor of the hole. Use a larger diameter, or tick "
                                    "'Cut right through'")
                chosen = [max(deep, key=lambda x: x[0])[1]]
        else:
            chosen = [min(rims, key=lambda t: abs(t.level))] if rims else []
        lo = min([t.low for t in chosen] + [0.0]) - 0.3
        hi = max([t.high for t in chosen] + [0.0]) + 0.3
        for _ in range(3):
            for t in [t for t in others if t.low < hi and t.high > lo]:
                others.remove(t)
                chosen.append(t)
                lo, hi = min(lo, t.low), max(hi, t.high)
        if not chosen:
            raise HoleError("The cylinder does not cut the model here")

        # 2. remove the old wall: what hangs on these edges, and loose scraps between them
        touched = np.concatenate([t.loop[on[t.loop]] for t in chosen])
        drop = np.zeros(len(f), bool)
        drop[inside] = np.isin(lab[g[:, 0]], np.unique(lab[touched])) if len(g) else False
        z, far = v[f][:, :, 2], np.linalg.norm(v[f][:, :, :2], axis=2).max(1)
        lone = len(chosen) == 1 and abs(chosen[0].turn) == 1
        if not lone:
            drop |= inside & (z.min(1) >= lo) & (z.max(1) <= hi)
        if through:  # nothing may stay in the way, also what is attached somewhere else
            ends = (lo - 2, hi + 2) if pairs else (-REACH, REACH)
            hit = inside & (z.min(1) < ends[1]) & (z.max(1) > ends[0])
            drop |= inside & np.isin(lab[f[:, 0]], np.unique(lab[f[hit].ravel()]))
            lo, hi = min(lo, z[drop].min(initial=lo)), max(hi, z[drop].max(initial=hi))
        old = v[f[drop]] if drop.any() else np.zeros((1, 3, 3))
        out = np.flatnonzero(~inside)
        lab2 = pieces(f[out])[f[out][:, 0]]
        size = np.zeros(lab2.max() + 1)
        np.maximum.at(size, lab2, far[out])
        scrap = (size[lab2] < radius + 0.8) & (z[out].min(1) >= lo) & (z[out].max(1) <= hi)
        drop[out[scrap]] = True
        f = f[~drop]

        # 3. every edge now open on the cylinder gets its part of the new wall
        tracks, gaps = [], []
        for lp in self._open(f):
            lp = np.array(lp)
            new = [frozenset(e) not in self.old_edges for e in zip(lp.tolist(), np.roll(lp, -1).tolist())]
            if on[lp].sum() < 2 or not any(new):
                continue
            t = _Track(v, lp, on, radius)
            v, col, holes = t.close_gaps(v, col, h)
            gaps += holes
            tracks.append(t)
        parts, rims = [], sorted((t for t in tracks if abs(t.turn) == 1), key=lambda t: t.level)
        flat = [t for t in tracks if t.turn == 0]
        flat += [t for t in tracks if abs(t.turn) > 1]
        heights, k, single = [], 0, None
        while k < len(rims):
            a = rims[k]
            b = rims[k + 1] if k + 1 < len(rims) else None
            if b is not None and a.turn > 0 > b.turn:
                v, col, w, high = _between(v, col, radius, a, b)
                parts.append(w)
                heights.append(high)
                k += 2
            else:
                single = a if single is None or abs(a.level) < abs(single.level) else single
                k += 1
        if single is not None and not heights:
            down = -1.0 if single.turn < 0 else 1.0
            depth = float((down * (old[:, :, 2] - single.level)).max()) if drop.any() else 0.0
            floor = not through and _axis_range(old[:, :, :2])[0].min() < 0.2 * radius and depth >= 0.4
            edge = v[single.ids, 2]
            z1 = float((edge.min() if down < 0 else edge.max()) + down * 0.5)
            z1 = min(z1, single.level - depth) if down < 0 else max(z1, single.level + depth)
            far_rim = None if floor else self._other_rim(v, f, on, radius, single.turn, single.level)
            v, col, end = _ring(v, col, radius, z1, single.ids)
            if far_rim is not None:  # bridge the gap to the surface on the other side
                lp, a = _ordered(v, far_rim, -single.turn)
                v[end[0], 2] = np.interp(end[1], a, v[lp, 2], period=2 * np.pi)
                strip = np.array(_zip(end[0], end[1], lp, a), dtype=np.int64)
                parts.append(strip if down < 0 else strip[:, ::-1])
            other = _Track.ring(v, end[0], radius, 1 if down < 0 else -1)
            pair = (other, single) if down < 0 else (single, other)
            v, col, w, high = _between(v, col, radius, *pair)
            parts.append(w)
            heights.append(high)
            if floor:
                v, col, cap = _floor(v, col, end[0], z1, down)
                parts.append(cap)
        for t in flat:
            v, col, w = _patch(v, col, radius, t.ids, np.column_stack([t.x, t.z]))
            parts.append(w)
            heights.append(float(np.ptp(t.z)))
        f = np.vstack([f] + parts)

        # 4. close the gaps between the old edge and the new round edge
        from .repair import fill_hole

        left = 0
        for lp in gaps:
            if np.linalg.norm(np.ptp(v[lp], axis=0)) > 2 * radius + 3.0:
                left += 1  # a large opening of the model itself
                continue
            nv, nf, _c = fill_hole(v, f, np.array(lp))
            if col is not None:
                col = np.vstack([col, np.tile(col[lp].mean(0), (len(nv), 1))])
            v, f = np.vstack([v, nv]), np.vstack([f, nf])
        self.info = {"radius": radius, "through": floor is None or not floor, "height": max(heights, default=0.0),
                     "gaps": len(gaps) - left, "left": left}
        return v, col, f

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


def make_perfect(mesh: Mesh, hole: Hole, through=None, force: bool = True) -> tuple[Mesh, dict]:
    """Replace the wall of ``hole`` by an exact cylinder of its radius. ``through``: cut to the other side
    even when the hole has a floor. ``force``: also where the surface around the hole is torn; otherwise
    HoleError. info: radius, height, through, gaps (closed beside the new edge), left (large ones left)."""
    w = _Work(mesh, hole, hole.radius)
    try:
        return w.put_back(*w.build(hole.radius, through)), w.info
    except HoleError:
        if not force:
            raise
    mended, n = _mend(mesh, hole)
    if n:
        w = _Work(mended, hole, hole.radius)
        try:
            got = w.build(hole.radius, through)
        except HoleError:
            got = None
        if got is not None:
            w.info["gaps"] = n
            return w.put_back(*got), w.info
    got = w.force(hole.radius, through)
    out = w.put_back(*got)
    for _ in range(3):  # torn places that touched each other come apart into small openings
        out, k = _mend(out, hole, size=4.0)
        n += k
        if not k:
            break
    w.info["gaps"] += n
    return out, w.info


def _mend(mesh, hole, beside=1.5, size=2.5):
    """Fill the small openings around the hole (not the hole itself). Returns (mesh, how many)."""
    from .repair import fill_holes, loop_size

    F = frame(hole.axis)
    loops = []
    for lp in trace_loops(open_edges(mesh.faces)):
        q = (mesh.vertices[lp] - hole.centre) @ F.T
        d = np.linalg.norm(q[:, :2], axis=1)
        if d.min() > hole.radius + beside or d.max() < hole.radius - 0.01 or np.abs(q[:, 2]).min() > REACH:
            continue
        if loop_size(mesh.vertices, lp) < size and round(_turns(q)[0]) == 0:
            loops.append(lp)
    if not loops:
        return mesh, 0
    out, n, _ = fill_holes(mesh, only=loops)
    return out, n


def smallest_clean_radius(mesh: Mesh, hole: Hole, through=None, more: float = 1.2, step: float = 0.05) -> float | None:
    """The smallest radius, from the hole's own upwards, at which nothing of the old wall is left."""
    start = max(hole.radius - 0.1, 0.2)
    found = _smallest(mesh, hole, through, start, more, step)
    if found is None:
        mended, n = _mend(mesh, Hole(hole.centre, hole.axis, start + more / 2))
        found = _smallest(mended, hole, through, start, more, step) if n else None
    return found


def _smallest(mesh, hole, through, start, more, step):
    from .heal import folded_faces, intersecting_faces

    w = _Work(mesh, hole, start + more)
    first = None
    for r in np.arange(start, start + more, step):
        try:
            v, _c, f = w.build(float(r), through)
        except HoleError:
            continue
        first = float(r) if first is None else first
        q = np.linalg.norm(v[f].mean(1)[:, :2], axis=1)
        part = Mesh(v, f[q < r + 0.8])
        if not len(folded_faces(part)) and not len(intersecting_faces(part)):
            return round(float(r), 3)
    return None if first is None else round(first, 3)


def has_floor(mesh: Mesh, hole: Hole, reach: float = REACH) -> bool:
    """Something closes the hole: a surface lies across its axis on the way out at either end."""
    F = frame(hole.axis)
    v = (mesh.vertices - hole.centre) @ F.T
    t = v[mesh.faces]
    lo, _ = _axis_range(t[:, :, :2])
    z = t[:, :, 2]
    return bool(((lo < 0.05 * hole.radius) & (z.min(1) < reach) & (z.max(1) > -reach)).any())
