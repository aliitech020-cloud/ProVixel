"""Long axis of any scan body from the scan alone: round posts as well as flat, wing-shaped ones.

What is common to all of them is one axis: the screw hole, the round post / stem and the flat top
all belong to it. Every direction is tried first (coarse, by voting for the circles the walls lie
on), then the best ones are fitted precisely to the hole, the stem and the top together."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .implant_fit import _perp_basis

HOLE_R = np.arange(0.6, 2.25, 0.1)
POST_R = np.arange(1.2, 3.65, 0.1)
SECTORS = 12


@dataclass
class BodyAxis:
    axis: np.ndarray  # unit, out of the jaw
    centre: np.ndarray  # on the axis, at the height of the top
    hole: float | None = None  # radius of the screw hole
    post: float | None = None  # radius of the round post / stem
    top: bool = False  # the flat top was used
    sigma: float = 0.0  # estimated uncertainty of the direction (degrees)
    basis: list = field(default_factory=list)
    score: float = 0.0


def _unit(d):
    return d / (np.linalg.norm(d) or 1.0)


def _hemisphere(step_deg):
    """Directions covering half the sphere about evenly."""
    n = int(2 * np.pi / np.radians(step_deg) ** 2)
    k = np.arange(n) + 0.5
    z = 1 - k / n
    phi = np.pi * (1 + 5 ** 0.5) * k
    s = np.sqrt(1 - z * z)
    return np.column_stack([s * np.cos(phi), s * np.sin(phi), z])


def _sectors(xy, w, need):
    """How many of the directions around the centre have wall (more than ``need`` mm2)."""
    k = ((np.arctan2(xy[:, 1], xy[:, 0]) / (2 * np.pi) + 0.5) * SECTORS).astype(int) % SECTORS
    return int((np.bincount(k, weights=w, minlength=SECTORS) > need).sum())


def _vote(p, n, w, radii, sign, reach=6.0, cell=0.2):
    """Centre and radius of the circle most of the wall lies on. ``sign`` +1: the wall faces its
    axis (a hole), -1: it faces away (a post). -> (area, centre, radius)"""
    size = int(2 * reach / cell) + 3
    best = (0.0, None, 0.0)
    for r in radii:
        c = p + sign * r * n
        ij = np.floor((c + reach) / cell).astype(int) + 1
        ok = ((ij > 0) & (ij < size - 1)).all(1)
        if ok.sum() < 5:
            continue
        g = np.bincount(ij[ok, 0] * size + ij[ok, 1], weights=w[ok], minlength=size * size).reshape(size, size)
        g = g[:-1] + g[1:]
        g = g[:, :-1] + g[:, 1:]  # 2 x 2 cells
        k = int(np.argmax(g))
        if g.flat[k] > best[0]:
            i, j = divmod(k, size - 1)
            best = (float(g.flat[k]), np.array([i, j]) * cell - reach, float(r))
    return best


def _coarse(a, P, N, w):
    """Score of a direction and a first centre (P relative to the click, N outward normals)."""
    t, u = _perp_basis(a)
    B = np.column_stack([t, u])
    na = N @ a
    wall = np.abs(na) < 0.35
    if wall.sum() < 15:
        return 0.0, None
    p, n, ww = P[wall] @ B, N[wall] @ B, w[wall]
    n = n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    total, centre = 0.0, None
    area, c, r = _vote(p, n, ww, HOLE_R, 1.0)
    if c is not None:
        rel = p - c
        d = np.linalg.norm(rel, axis=1)
        on = (np.abs(d - r) < 0.25) & (np.einsum("ij,ij->i", rel, n) < -0.8 * d)
        if _sectors(rel[on], ww[on], 0.04) >= 8:
            total += 3.0 * min(float(ww[on].sum()), 10.0)
            centre = c
    if centre is None:
        area, c, r = _vote(p, n, ww, POST_R, -1.0)
        if c is None:
            return 0.0, None
        centre = c
    rel = p - centre
    d = np.linalg.norm(rel, axis=1)
    out = np.einsum("ij,ij->i", rel, n) > 0.85 * d
    h = np.bincount(np.minimum((d[out] / 0.2).astype(int), 30), weights=ww[out], minlength=31)
    h = h[:-1] + h[1:]
    k = 6 + int(np.argmax(h[6:18]))
    on = out & (d >= 0.2 * k) & (d < 0.2 * (k + 2))
    if _sectors(rel[on], ww[on], 0.04) >= 5:
        total += min(float(ww[on].sum()), 25.0)
    cap = (na > 0.98) & (np.linalg.norm(P @ B - centre, axis=1) < 6)
    if cap.any():  # flat top: much surface at one height
        z = P[cap] @ a
        h = np.bincount(((z - z.min()) / 0.15).astype(int), weights=w[cap])
        total += 0.6 * min(float((h[:-1] + h[1:]).max() if len(h) > 1 else h.max()), 20.0)
    return total * np.exp(-(np.linalg.norm(centre) / 6.0) ** 2), centre


def _solve(a, c, P, w, groups, cap):
    """One robust least-squares step. ``groups``: [(indices, radius)], all around the same axis;
    ``cap``: indices of the flat top or None. -> (axis, centre, normal matrix, rms)"""
    t, u = _perp_basis(a)
    rows, res, wt = [], [], []
    k = len(groups)
    m = 4 + k + (cap is not None)
    for g, (idx, r) in enumerate(groups):
        rel = P[idx] - c
        h = rel @ a
        lat = rel - np.outer(h, a)
        d = np.linalg.norm(lat, axis=1) + 1e-12
        e = lat / d[:, None]
        J = np.zeros((len(idx), m))
        J[:, 0], J[:, 1] = -h * (e @ t), -h * (e @ u)  # tilting the axis
        J[:, 2], J[:, 3] = -(e @ t), -(e @ u)  # moving it
        J[:, 4 + g] = -1.0
        rows.append(J)
        res.append(d - r)
        wt.append(w[idx])
    if cap is not None:
        rel = P[cap] - c
        z = rel @ a
        z0 = np.average(z, weights=w[cap])
        J = np.zeros((len(cap), m))
        J[:, 0], J[:, 1], J[:, -1] = rel @ t, rel @ u, -1.0
        rows.append(J)
        res.append(z - z0)
        wt.append(w[cap])
    J, e, ww = np.vstack(rows), np.concatenate(res), np.concatenate(wt)
    rob = ww / (1 + (e / 0.06) ** 2) ** 2
    H = (J * rob[:, None]).T @ J
    x = -np.linalg.lstsq(H + 1e-9 * np.eye(m), J.T @ (rob * e), rcond=None)[0]
    x[:2] = np.clip(x[:2], -0.15, 0.15)
    rms = float(np.sqrt((rob * e * e).sum() / max(rob.sum(), 1e-9)))
    return _unit(a + x[0] * t + x[1] * u), c + x[2] * t + x[3] * u, H, rms


def _refine(a, c, P, N, w):
    """Precise axis from the hole, the post and the top around a first guess."""
    def parts(a, c, tol, only=None):
        rel = P - c
        h = rel @ a
        lat = rel - np.outer(h, a)
        d = np.linalg.norm(lat, axis=1) + 1e-12
        na = N @ a
        rad = np.einsum("ij,ij->i", lat, N) / d
        out = {}
        for name, sel, lo, hi, need in (("hole", rad < -0.8, 0.55, 2.4, 8), ("post", rad > 0.88, 1.1, 3.7, 5)):
            if only not in (None, name):
                continue
            # a tapered body is no post: its walls must run along the axis
            sel = sel & (np.abs(na) < (0.3 if name == "hole" or tol > 0.2 else 0.17)) & (d > lo) & (d < hi) & (np.abs(h) < 12)
            if sel.sum() < 12:
                continue
            hist = np.bincount((d[sel] / 0.1).astype(int), weights=w[sel], minlength=40)
            hist = np.convolve(hist, np.ones(3), "same")
            r = 0.1 * int(np.argmax(hist)) + 0.05
            for _ in range(3):
                on = sel & (np.abs(d - r) < max(tol, 0.1))
                if on.sum() < 10:
                    break
                r = float(np.average(d[on], weights=w[on]))
            idx = np.flatnonzero(sel & (np.abs(d - r) < tol))
            if len(idx) < 12:
                continue
            _t = np.column_stack(_perp_basis(a))
            if _sectors(lat[idx] @ _t, w[idx], 0.03) >= need:
                out[name] = (idx, r)
        # flat top: the height with most surface facing up around the axis
        up = np.flatnonzero((na > 0.96) & (d < 6.5))
        cap = None
        if len(up) > 15:
            z = h[up]
            b = ((z - z.min()) / 0.15).astype(int)
            hist = np.convolve(np.bincount(b, weights=w[up]), np.ones(3), "same")
            z0 = z.min() + 0.15 * (int(np.argmax(hist)) + 0.5)
            q = up[np.abs(z - z0) < 0.7]
            for lim in (0.35, 0.15, 0.1):  # plane through it
                if len(q) < 15:
                    break
                m = np.average(P[q], axis=0, weights=w[q])
                _, _, vt = np.linalg.svd((P[q] - m) * np.sqrt(w[q])[:, None], full_matrices=False)
                pn = vt[2] if vt[2] @ a > 0 else -vt[2]
                q = up[(np.abs((P[up] - m) @ pn) < lim) & (N[up] @ pn > 0.98)]
            if len(q) >= 15 and w[q].sum() > 3.0:
                cap = (q, pn)
        return out, cap

    def fit(a, c, use_cap, only=None, rounds=((0.3, 4), (0.18, 4), (0.12, 5))):
        H = rms = None
        if only:  # first the hole alone, then everything around its axis
            for _ in range(8):
                g, _cap = parts(a, c, 0.4, only)
                if not g:
                    return None
                a, c, H, rms = _solve(a, c, P, w, list(g.values()), None)
        for tol, times in rounds:
            for _ in range(times):
                g, cap = parts(a, c, tol)
                if not g:
                    return None
                groups = list(g.values())
                a, c, H, rms = _solve(a, c, P, w, groups, cap[0] if use_cap and cap else None)
        g, cap = parts(a, c, 0.12)
        if not g:
            return None
        # uncertainty of the direction; scan errors are alike over about a square millimetre
        cov = np.linalg.pinv(H[:4, :4] - H[:4, 4:] @ np.linalg.pinv(H[4:, 4:]) @ H[4:, :4])
        sig = float(np.degrees(np.sqrt(max(cov[0, 0] + cov[1, 1], 0.0)) * max(rms, 0.02) * 1.5))
        return a, c, g, cap, sig

    def rate(a, c, g, cap):
        """Surface that really lies on the fitted shapes (within a few hundredths of a mm)."""
        total = 0.0
        for name, limit, gain in (("hole", 10.0, 3.0), ("post", 25.0, 1.0)):
            if name in g:
                i, r = g[name]
                rel = P[i] - c
                lat = rel - np.outer(rel @ a, a)
                tight = w[i] * np.exp(-((np.linalg.norm(lat, axis=1) - r) / 0.05) ** 2)
                around = _sectors(lat @ np.column_stack(_perp_basis(a)), tight, 0.02) / SECTORS
                area = float(tight.sum())
                total += gain * around * (min(area, limit) + 0.5 * max(area - limit, 0.0))
        square = False
        if cap is not None and np.degrees(np.arccos(np.clip(a @ cap[1], -1, 1))) < 1.5:
            z = P[cap[0]] @ a
            e = z - np.median(z)
            total += 0.4 * min(float((w[cap[0]] * np.exp(-(e / 0.05) ** 2)).sum()), 15.0)
            square = True
        return total, square

    # with the flat top held square to the axis, and from the walls alone (the top may be sloped by
    # design); what more of the surface agrees with is right
    use = None
    for with_top, only in ((True, None), (False, None), (False, "hole")):
        got = fit(a, c, with_top, only)
        if got is None:
            continue
        total, square = rate(*got[:4])
        if use is None or total > use[0] * 1.15:
            use = (total, square and with_top, got)
    if use is None:
        return None
    score, used_cap, (a, c, g, cap, sig) = use
    basis = [k for k in ("hole", "post") if k in g] + (["top"] if used_cap else [])
    if cap is not None:
        top = float(np.average(P[cap[0]], axis=0, weights=w[cap[0]]) @ a)
    else:
        top = float(max((P[i] @ a).max() for i, _r in g.values()))
    centre = c + (top - c @ a) * a
    return BodyAxis(a, centre, g["hole"][1] if "hole" in g else None, g["post"][1] if "post" in g else None,
                    used_cap, sig, basis, score * np.exp(-(np.linalg.norm(c - (c @ a) * a) / 6.0) ** 2))


def _smooth_normals(f, N, w, rounds=2):
    """Triangle normals averaged with their neighbours' (scan noise)."""
    _, f = np.unique(f, return_inverse=True)
    f = f.reshape(-1, 3)
    n = int(f.max()) + 1
    for _ in range(rounds):
        W = N * w[:, None]
        V = np.column_stack([np.bincount(f.ravel(), weights=np.repeat(W[:, k], 3), minlength=n) for k in range(3)])
        V /= np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
        N = V[f].sum(1)
        N /= np.linalg.norm(N, axis=1, keepdims=True) + 1e-12
    return N


def _search(P, N, w, origin, look, near=None, out=None):
    """Best axis around ``origin``. ``near``: only refine around this earlier result. ``out``: the
    side the scan is open to (its mean normal); axes far from it are unlikely."""
    P = P - origin
    sel = np.linalg.norm(P, axis=1) < 8.5
    P, N, w = P[sel], N[sel], w[sel]
    if len(P) < 40:
        return None
    rng = np.random.default_rng(0)

    def sample(count):
        if len(P) <= count:
            return P, N, w
        pick = rng.choice(len(P), count, p=w / w.sum())
        return P[pick], N[pick], np.full(count, w.sum() / count)

    Pc, Nc, wc = sample(2500)
    flats = _flat_normals(Pc, Nc, wc)
    if near is None:
        dirs = _hemisphere(9.0)
        dirs = np.vstack([dirs, -dirs])
        dirs = np.vstack([dirs[dirs @ look > -0.3], flats])
        if out is not None:  # a scan body leans less than 60 degrees from the jaw's open side
            dirs = dirs[dirs @ out > 0.5]
    else:
        t, u = _perp_basis(near.axis)
        lean = [near.axis] + [_unit(near.axis + 0.09 * (np.cos(k) * t + np.sin(k) * u))
                              for k in np.arange(6) * np.pi / 3]
        dirs = np.vstack([lean, flats[flats @ near.axis > 0.95]])
    cand = []
    for a in dirs:
        s, c = _coarse(a, Pc, Nc, wc)
        if c is not None and s > 3:
            cand.append((s, a, np.column_stack(_perp_basis(a)) @ c))
    cand.sort(key=lambda x: -x[0])
    data = sample(6000) if near is None else (P, N, w)
    best, tried = None, []
    for _s, a, c in cand:
        if len(tried) >= (6 if near is None else 3):
            break
        if any(a @ b > 0.994 and np.linalg.norm(c - d) < 0.8 for b, d in tried):
            continue
        tried.append((a, c))
        r = _refine(a, c, *data)
        if r is not None and out is not None and r.axis @ out < 0.45:
            r.score *= 0.4
        if r is not None and (best is None or r.score > best.score):
            best = r
    if best is not None:
        best.centre = best.centre + origin
    return best


def find_axis(vertices, faces, click, look) -> BodyAxis | None:
    """The scan body's axis at a clicked point (world). ``look``: unit vector towards the viewer."""
    v, click, look = np.asarray(vertices, float), np.asarray(click, float), _unit(np.asarray(look, float))
    f = faces[(np.linalg.norm(v - click, axis=1) < 14.0)[faces].all(1)]
    if len(f) < 40:
        return None
    if len(f) > 60000:  # very dense scan: enough triangles for the same precision
        f = f[np.random.default_rng(0).choice(len(f), 60000, replace=False)]
    tri = v[f] - click
    cr = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(cr, axis=1)
    ok = ln > 1e-10
    P, N, w = tri[ok].mean(1), cr[ok] / ln[ok][:, None], ln[ok] / 2
    N = _smooth_normals(f[ok], N, w)
    dist = np.linalg.norm(P, axis=1)
    seen = np.argsort(dist)[:12]
    out = (N * w[:, None]).sum(0) / w.sum()
    out = _unit(out) if np.linalg.norm(out) > 0.25 else None  # a closed or isolated piece has no side
    # the scan (or, for an isolated piece, the clicked surface) faces the viewer: which way the normals point
    if (out @ look if out is not None else (N[seen] @ look * w[seen]).sum()) < 0:
        N, out = -N, None if out is None else -out
    # Search from the click and from inside the body behind it; then once more around the axis found, so
    # that the result does not depend on where the scan body was clicked.
    inside = -3.0 * _unit((N[seen] * w[seen][:, None]).sum(0))
    results = [r for r in (_search(P, N, w, o, look, out=out) for o in (np.zeros(3), inside)) if r is not None]
    if not results:
        return None
    best = max(results, key=lambda r: r.score)
    for depth in (1.0, 2.5):
        again = _search(P, N, w, best.centre - depth * best.axis, look, near=best, out=out)
        if again is not None and again.score > 0.9 * best.score:
            best = again
    if best.score < 8 or np.linalg.norm(best.centre - (best.centre @ best.axis) * best.axis) > 6.5:
        return None
    # out of the jaw: the surroundings lie below the scan body
    rel = P - best.centre
    h = rel @ best.axis
    lat = np.linalg.norm(rel - np.outer(h, best.axis), axis=1)
    body, around = lat < 3.0, (lat > 5.5) & (lat < 11)
    if around.any() and w[around].sum() > 15 and body.any():
        up = np.average(h[body], weights=w[body]) - np.average(h[around], weights=w[around])
    else:
        up = best.axis @ look
    if up < 0:
        best.axis = -best.axis
    best.centre = best.centre + click
    return best


def _flat_normals(P, N, w, count=8):
    """Normals of the largest flat areas (a top square to the axis is the best first guess)."""
    out, left = [], np.ones(len(P), bool)
    seeds = np.random.default_rng(1).choice(len(P), min(len(P), 60), replace=False)
    planes = []
    for s in seeds:
        n = N[s]
        for _ in range(2):
            on = (N @ n > 0.985) & (np.abs((P - P[s]) @ n) < 0.15)
            if on.sum() < 5:
                break
            n = _unit((N[on] * w[on][:, None]).sum(0))
        planes.append((float(w[on].sum()), n))
    planes.sort(key=lambda x: -x[0])
    for _a, n in planes:
        if all(n @ m < 0.995 for m in out):
            out.append(n)
        if len(out) >= count:
            break
    return np.array(out).reshape(-1, 3)
