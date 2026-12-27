"""Copy an implant platform (the seat with its cone and the start of the screw channel) and put it in the
place of another one: the copy is matched to what is there, the old seat is cut out, the new one joined."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .mesh import Mesh
from .model_builder import open_edges, trace_loops
from .perfect_hole import SIDES, Hole, HoleError, _cut, _mend, _ordered, _refine, _split, _turns, _Work, _zip, find_hole, frame

GAP = 0.5  # mm: width of the ring that joins the new seat to the surface around it


class PlatformError(Exception):
    pass


@dataclass
class Platform:
    """In its own directions: z = along the axis, out of the seat; z = 0 at the clicked place."""

    v: np.ndarray
    f: np.ndarray
    rim: np.ndarray  # outer edge (vertex ids)
    channel: np.ndarray | None  # edge across the screw channel
    radius: float
    bottom: float  # height of the channel's edge
    colors: np.ndarray | None = None


@dataclass
class Seat:
    """Where the copy is: point = v @ F + centre."""

    F: np.ndarray
    centre: np.ndarray
    error: float = 0.0  # mm, typical distance to the old seat
    match: float = 0.0  # share of the copy that lies on the old seat
    lift: float = field(default=0.0)
    turn: float = field(default=0.0)

    def moved(self, lift, turn):
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        F = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]]) @ self.F
        return Seat(F, self.centre + lift * self.F[2], self.error, self.match, lift, turn)


# ------------------------------------------------------------------ cutting out a seat
def _cut_plane(v, col, f, z0):
    z = v[:, 2]
    v = v.copy()
    v[np.abs(z - z0) < 0.003, 2] = z0
    s = np.sign(v[:, 2] - z0).astype(int)
    e = np.sort(np.stack([f, np.roll(f, -1, 1)], 2), 2).astype(np.int64)
    hit = s[e[:, :, 0]] * s[e[:, :, 1]] < 0
    if not hit.any():
        return v, col, f
    key = e[:, :, 0] * len(v) + e[:, :, 1]
    cut = np.unique(key[hit])
    a, b = cut // len(v), cut % len(v)
    t = ((z0 - v[a, 2]) / (v[b, 2] - v[a, 2]))[:, None]
    m = np.where(hit, len(v) + np.minimum(np.searchsorted(cut, key), len(cut) - 1), -1)
    new = v[a] + t * (v[b] - v[a])
    new[:, 2] = z0
    v = np.vstack([v, new])
    if col is not None:
        col = np.vstack([col, col[a] + t * (col[b] - col[a])])
    keep = (m < 0).all(1)
    more = [x for p, k in zip(f[~keep].tolist(), m[~keep].tolist()) for x in _split(p, k)]
    return v, col, np.vstack([f[keep], np.array(more, dtype=f.dtype)])


def _around(v, loops, on):
    """Loops that go once around the axis with every point in ``on``: (loop, turn)."""
    out = []
    for lp in loops:
        lp = np.array(lp)
        if on[lp].all():
            turn, path = _turns(v[lp])
            if abs(abs(turn) - 1) < 0.1 and path < 1.3 and (np.linalg.norm(v[lp, :2], axis=1) > 0.05).all():
                out.append((lp, 1 if turn > 0 else -1))
    return out


def _pieces(f, blocked, n):
    """Piece number of every triangle; the edges in ``blocked`` (pairs) separate pieces."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).astype(np.int64)
    key = e[:, 0] * n + e[:, 1]
    fid = np.tile(np.arange(len(f)), 3)
    if len(blocked):
        b = np.sort(blocked, 1).astype(np.int64)
        ok = ~np.isin(key, b[:, 0] * n + b[:, 1])
        key, fid = key[ok], fid[ok]
    order = np.argsort(key, kind="stable")
    key, fid = key[order], fid[order]
    same = np.flatnonzero(key[1:] == key[:-1])
    g = coo_matrix((np.ones(len(same)), (fid[same], fid[same + 1])), shape=(len(f), len(f)))
    return connected_components(g, directed=False)[1]


def _cylinder(work, radius):
    """The surface cut along the cylinder: v, colours, outside, inside, edges facing outwards."""
    h = 2 * np.pi * radius / SIDES
    v, col, f = _refine(work.v, work.col, work.f, radius, h)
    v, col, f, inside, on = _cut(v, col, f, radius, h)
    outside, g = f[~inside], f[inside]
    rims = [r for r in _around(v, work._open(outside), on) if r[1] < 0]
    return v, col, outside, g, rims


def _seat_part(work, radius, bottom, need_channel=None, cut=None):
    """Cut the seat out along the cylinder ``radius`` and across the channel at height ``bottom``.
    -> v, colours, faces outside, faces of the seat, faces deeper in the channel, rim, channel edge."""
    v, col, outside, g, rims = cut or _cylinder(work, radius)
    if not rims or not len(g):
        raise PlatformError("The surface around the seat is not closed at this diameter")
    v, col, g = _cut_plane(v, col, g, bottom)
    flat = v[:, 2] == bottom
    above = g[(v[g][:, :, 2] >= bottom).all(1) & (v[g][:, :, 2] > bottom).any(1)]
    sections = _around(v, trace_loops(open_edges(above)) if len(above) else [], flat)
    # the channel's edge is walked so that its wall faces the axis
    sections = [s for s in sections if np.linalg.norm(v[s[0], :2], axis=1).max() < radius - 1e-6 and s[1] < 0]
    channel = min((s[0] for s in sections), key=lambda lp: np.linalg.norm(v[lp, :2], axis=1).mean(), default=None)
    if need_channel and channel is None:
        raise PlatformError("There is no closed channel at this depth")
    block = np.column_stack([channel, np.roll(channel, -1)]) if channel is not None else np.zeros((0, 2), int)
    lab = _pieces(g, block, len(v))
    rim_sets = []
    for lp, _t in rims:
        own = np.unique(lab[np.isin(g, lp).sum(1) >= 2])
        if len(own):
            rim_sets.append((abs(v[lp, 2].mean()), lp, own))
    if channel is not None:
        seat = np.unique(lab[(np.isin(g, channel).sum(1) >= 2) & (v[g][:, :, 2].max(1) > bottom)])
        rim_sets = [r for r in rim_sets if np.isin(r[2], seat).any()]
    if not rim_sets:
        raise PlatformError("The seat is not connected to the surface around it")
    _d, rim, own = min(rim_sets, key=lambda r: r[0])
    mine = np.isin(lab, own)
    part = g[mine]
    # exactly these two edges may be open
    known = {frozenset(x) for lp in (rim, channel) if lp is not None for x in zip(lp.tolist(), np.roll(lp, -1).tolist())}
    loose = [x for x in open_edges(part).tolist() if frozenset(x) not in known]
    return v, col, outside, part, g[~mine], rim, channel, len(loose)


def copy_platform(mesh: Mesh, hole: Hole, radius: float, depth: float) -> Platform:
    """``hole.axis`` points out of the seat; ``depth``: how far down the channel, from the clicked height."""
    w = _Work(mesh, hole, radius + 0.1)
    v, col, _o, part, _rest, rim, channel, loose = _seat_part(w, radius, -float(depth))
    if loose:
        raise PlatformError("This seat has holes or tears; copy an undamaged one, or repair it first")
    used, inv = np.unique(part, return_inverse=True)
    at = np.full(len(v), -1)
    at[used] = np.arange(len(used))
    return Platform(v[used], inv.reshape(-1, 3), at[rim], None if channel is None else at[channel], float(radius),
                    -float(depth), None if col is None else col[used])


# ------------------------------------------------------------------ the size of the seat
def _samples(v, f, spacing, seed=0):
    t = v[f]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ok = ln > 1e-10
    t, n, ln = t[ok], n[ok], ln[ok]
    rng = np.random.default_rng(seed)
    count = ln / 2 / spacing ** 2
    count = np.floor(count).astype(int) + (rng.random(len(count)) < count % 1)
    k = np.repeat(np.arange(len(t)), count)
    a, b = rng.random(len(k)), rng.random(len(k))
    over = a + b > 1
    a[over], b[over] = 1 - a[over], 1 - b[over]
    p = t[k, 0] + a[:, None] * (t[k, 1] - t[k, 0]) + b[:, None] * (t[k, 2] - t[k, 0])
    return p, (n / ln[:, None])[k]


def measure_platform(mesh: Mesh, hole: Hole, reach: float = 6.0) -> tuple[float, float]:
    """(radius, depth) of the round seat around ``hole``: as far as the surface is round about the axis,
    and into the channel until its diameter stays the same."""
    w = _Work(mesh, hole, reach)
    near = np.abs(w.v[w.f][:, :, 2]).min(1) < 8
    p, n = _samples(w.v, w.f[near], 0.06)
    r = np.linalg.norm(p[:, :2], axis=1)
    # only what is seen from the seat: not the back of the body, nor its outer sides
    outer = (n[:, 0] * p[:, 0] + n[:, 1] * p[:, 1]) / np.maximum(r, 0.1)
    ok = (r < reach) & (np.abs(p[:, 2]) < 8) & (n[:, 2] > -0.3) & ~((outer > 0.5) & (n[:, 2] < 0.5))
    p, n, r = p[ok], n[ok], r[ok]
    side = np.linalg.norm(n[:, :2], axis=1)
    off = np.abs(p[:, 0] * n[:, 1] - p[:, 1] * n[:, 0]) / np.maximum(r, 0.1)  # how much the normal misses the axis
    ok = (off < 0.12) | (side < 0.1)
    step = 0.15
    i, j = (r / step).astype(int), np.floor((p[:, 2] + 8) / step).astype(int)
    sec = ((np.arctan2(p[:, 1], p[:, 0]) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    nr, nz = int(reach / step) + 2, int(16 / step) + 2
    seen = np.zeros((nr, nz, 24), bool)
    seen[i[ok], j[ok], sec[ok]] = True
    # a sloping line crosses the borders of cells: count a cell together with its neighbours
    wide = seen.copy()
    wide[1:] |= seen[:-1]
    wide[:, 1:] |= seen[:, :-1]
    full = seen.any(2) & (wide.sum(2) >= 20)
    from scipy.ndimage import label

    lab, _ = label(full, structure=np.ones((3, 3)))
    i0, j0 = int(hole.radius / step), int(8 / step)
    cells = np.argwhere(full)
    if not len(cells):
        return hole.radius + 0.6, 1.5
    c = cells[np.argmin(((cells - [i0, j0]) ** 2).sum(1))]
    mine = lab == lab[tuple(c)]
    # outwards from the hole, until the surface is no longer round or falls away beyond the edge of the seat
    edge, top, highest = i0, -np.inf, {}
    for ii in range(i0, nr):
        z = np.flatnonzero(mine[ii])
        if not len(z):
            if ii > i0 + 1:
                break
            continue
        if z.max() * step < top - 0.2:
            break
        highest[ii] = z.max() * step
        top = max(top, highest[ii])
    edge = max((ii for ii, z in highest.items() if z > top - 0.1), default=i0)
    radius = (edge + 0.3) * step
    lines = [(jj, np.flatnonzero(mine[:, jj]).min()) for jj in np.flatnonzero(mine.any(0)) if jj <= j0 + 4]
    inner = {jj: ii for jj, ii in lines}
    low = min(inner)
    last = low
    for jj in sorted(inner):  # from the deep end outwards: where the channel first changes its width
        if abs(inner[jj] - inner[low]) > 1:
            break
        last = jj
    bottom = max(last * step - 8 - 0.6, low * step - 8 + 0.2)
    bottom = min(bottom, -0.4)
    return float(np.clip(radius, hole.radius + 0.15, reach)), float(np.clip(-bottom, 0.4, 7.5))


# ------------------------------------------------------------------ matching
def _between(a, b):
    """Rotation matrix that turns direction ``a`` into ``b`` the short way."""
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    x, c = np.cross(a, b), float(a @ b)
    if c < -0.9999:
        q = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.8 else [0, 1.0, 0])
        q /= np.linalg.norm(q)
        return 2 * np.outer(q, q) - np.eye(3)
    K = np.array([[0, -x[2], x[1]], [x[2], 0, -x[0]], [-x[1], x[0], 0]])
    return np.eye(3) + K + K @ K / (1 + c)


def _rot(w):
    a = np.linalg.norm(w)
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def seat_platform(plat: Platform, mesh: Mesh, click, out, F0) -> Seat:
    """Find where the copy fits on the seat that was clicked. ``out``: towards the viewer; ``F0``: the copy's
    directions as it stands at its original place (its turn about the axis is kept when nothing else decides)."""
    click = np.asarray(click, float)
    h = find_hole(mesh, click)
    if h is None:
        raise PlatformError("No round hole found here. Click on its wall or edge")
    axis = h.axis if h.axis @ out > 0 else -h.axis
    F = F0 @ _between(F0[2], axis).T
    w = _Work(mesh, Hole(h.centre, axis, h.radius), plat.radius + 1.0)
    near = np.abs(w.v[w.f][:, :, 2]).min(1) < 10
    q, qn = _samples(w.v, w.f[near], 0.07)
    q, qn = q @ w.F + h.centre, qn @ w.F
    tree = cKDTree(q)
    p, pn = _samples(plat.v, plat.f, 0.12, 1)
    if len(p) > 6000:
        k = np.random.default_rng(2).choice(len(p), 6000, replace=False)
        p, pn = p[k], pn[k]
    some = np.random.default_rng(3).permutation(len(p))[:900]

    def rough(F, c):
        d, i = tree.query(p[some] @ F + c, distance_upper_bound=0.4)
        hit = np.isfinite(d)
        good = np.zeros(len(some))
        good[hit] = np.clip(1 - d[hit] / 0.4, 0, 1) * ((pn[some][hit] @ F * qn[i[hit]]).sum(1) > 0.5)
        return good.mean()

    def settle(F, c):
        for k in range(50):
            x = p @ F + c
            d, i = tree.query(x)
            n = qn[i]
            e = ((x - q[i]) * n).sum(1)
            cap = max(0.6 * 0.88 ** k, 0.05)
            use = (d < cap + 0.12) & (np.abs(e) < cap) & ((pn @ F * n).sum(1) > 0.6)
            if use.sum() < 60:
                return F, c, 1.0, 0.0
            wt = (1 - (e[use] / cap) ** 2) ** 2
            A = np.hstack([np.cross(x[use] - c, n[use]), n[use]]) * wt[:, None]
            # without anything that holds it, the copy must not turn or slide
            s = np.linalg.lstsq(np.vstack([A, 1e-3 * wt.sum() * np.eye(6) * 0.05]),
                                np.append(-e[use] * wt, np.zeros(6)), rcond=1e-6)[0]
            F, c = F @ _rot(s[:3]).T, c + s[3:]
            if k > 25 and np.abs(s).max() < 1e-6:
                break
        x = p @ F + c
        d, i = tree.query(x)
        e = np.abs(((x - q[i]) * qn[i]).sum(1))
        near = (d < 0.2) & (e < 0.05) & ((pn @ F * qn[i]).sum(1) > 0.6)
        return F, c, float(np.sqrt(np.mean(e[near] ** 2))) if near.any() else 1.0, float(near.mean())

    lifts = np.arange(-5, 5.01, 0.1)
    order = np.argsort([-rough(F, h.centre + z * axis) for z in lifts])
    starts = []
    for k in order:
        if all(abs(lifts[k] - s) > 0.35 for s in starts):
            starts.append(lifts[k])
        if len(starts) == 4:
            break
    best = max((settle(F, h.centre + z * axis) for z in starts), key=lambda r: r[3] - r[2])
    turned = [(rough(_rot(np.radians(a) * np.array([0, 0, 1.0])) @ best[0], best[1]), a) for a in range(5, 360, 5)]
    base = rough(best[0], best[1])
    for q0, a in sorted(turned, reverse=True)[:3]:  # another turn only when it fits clearly better (hex, notches)
        if q0 > base + 0.01:
            r = settle(_rot(np.radians(a) * np.array([0, 0, 1.0])) @ best[0], best[1])
            if r[3] > best[3] + 0.02:
                best = r
    if best[3] < 0.1:
        raise PlatformError("The copy does not fit on this hole. Look at the seat from the same side as when copying")
    return Seat(best[0], best[1], best[2], best[3])


# ------------------------------------------------------------------ replacing
def replace_platform(mesh: Mesh, plat: Platform, seat: Seat) -> tuple[Mesh, dict]:
    """Cut the old seat out and join the copy. Raises PlatformError; the given mesh is not changed."""
    hole = Hole(seat.centre, seat.F[2], plat.radius)
    reason = None
    for mended in (False, True):
        if mended:
            mesh, n = _mend(mesh, hole, beside=2.0, size=3.0)
            if not n:
                break
        w = _Work(mesh, hole, plat.radius + 1.7, F=seat.F)
        found = None  # a clean cut is best; tears inside the old seat do not matter, it goes anyway
        for extra in np.arange(GAP, 1.61, 0.1):
            cut = _cylinder(w, plat.radius + extra)
            for deeper in ((0.25, 0.4, 0.6, 0.9, 1.3, 1.8, 2.5) if plat.channel is not None else (0.25,)):
                try:
                    got = _seat_part(w, plat.radius + extra, plat.bottom - deeper, plat.channel is not None, cut)
                except (PlatformError, HoleError) as exc:
                    reason = exc
                    if "surface around" in str(exc):
                        break  # deeper does not help
                    continue
                if found is None or got[7] < found[7]:
                    found = got
                if not got[7]:
                    break
            if found and not found[7]:
                break
        if found:
            break
    else:
        found = None
    if not found:
        text = str(reason or "The old seat could not be cut out")
        raise PlatformError(text + ". Copy the seat with a smaller diameter or depth, or repair this hole first")
    v, col, outside, _old, rest, rim, channel, _loose = found
    if len(rest):  # loose flakes of the old seat, attached to nothing
        lab = connected_components(coo_matrix((np.ones(2 * len(rest)), (np.append(rest[:, 0], rest[:, 1]),
                                                                       np.append(rest[:, 1], rest[:, 2]))),
                                              shape=(len(v),) * 2), directed=False)[1]
        z, far = v[rest][:, :, 2], np.linalg.norm(v[rest][:, :, :2], axis=2).max(1)
        stays = (z.min(1) < plat.bottom) | (z.max(1) > plat.v[:, 2].max() + 0.5) | (far > plat.radius + 0.4)
        if channel is not None:
            stays |= np.isin(rest, channel).any(1)
        rest = rest[np.isin(lab[rest[:, 0]], np.unique(lab[rest[stays, 0]]))]
    base = len(v)
    v = np.vstack([v, plat.v])
    if col is not None:
        like = plat.colors if plat.colors is not None else np.tile(col[rim].mean(0), (len(plat.v), 1))
        col = np.vstack([col, like])
    faces = [outside, rest, plat.f + base]
    # the ring around the seat
    inner, outer = _ordered(v, plat.rim + base, -1), _ordered(v, rim, -1)
    ang = np.arange(SIDES) * 2 * np.pi / SIDES

    def along(edge, k):
        val = v[edge[0], 2] if k == 2 else np.linalg.norm(v[edge[0], :2], axis=1)
        return np.interp(ang, edge[1], val, period=2 * np.pi)

    rows, rings, first = 4, [inner], len(v)
    for k in range(1, rows):
        t = k / rows
        r, z = (1 - t) * along(inner, 0) + t * along(outer, 0), (1 - t) * along(inner, 2) + t * along(outer, 2)
        rings.append((np.arange(len(v), len(v) + SIDES), ang))
        v = np.vstack([v, np.column_stack([r * np.cos(ang), r * np.sin(ang), z])])
        if col is not None:
            col = np.vstack([col, np.tile(col[rim].mean(0), (SIDES, 1))])
    rings.append(outer)
    for a, b in zip(rings, rings[1:]):
        faces.append(np.array(_zip(a[0], a[1], b[0], b[1]), dtype=np.int64)[:, ::-1])
    free = np.zeros(len(v), bool)
    free[first:] = True
    # the channel below
    if plat.channel is not None and channel is not None:
        # both edges run the same way round: seen from the seat, material on the outside
        low, high = _ordered(v, channel, -1), _ordered(v, plat.channel + base, -1)
        faces.append(np.array(_zip(low[0], low[1], high[0], high[1]), dtype=np.int64)[:, ::-1])
    f = np.vstack(faces)
    from .heal import intersecting_faces
    from .repair import fair_smooth, fill_holes

    def crossing(v):
        part = np.vstack([plat.f + base] + faces[3:] + [outside[np.linalg.norm(v[outside].mean(1)[:, :2], axis=1)
                                                               < plat.radius + 3]])
        return len(intersecting_faces(Mesh(v, part)))

    smooth = fair_smooth(v, f, free)
    if np.isfinite(smooth).all() and np.abs(smooth - v).max() < 0.6 and crossing(smooth) <= crossing(v):
        v = smooth
    out = w.put_back(v, col, f)
    if plat.channel is None and channel is not None:  # the copy is closed below: close the old channel, too
        c = v[channel] @ w.F + w.centre
        tree = cKDTree(c)
        loops = [lp for lp in trace_loops(open_edges(out.faces)) if tree.query(out.vertices[lp])[0].max() < 1e-6]
        out, _n, _ = fill_holes(out, only=loops)
    return out, {"radius": plat.radius, "crossing": crossing(v), "mended": n if mended else 0}
