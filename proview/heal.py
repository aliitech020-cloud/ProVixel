"""Defects of a mesh whose edges are all in order: folded triangles (a piece of surface turned over on
itself, seen as dark slits) and surfaces passing through each other - and rebuilding a small area."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .mesh import Mesh

FOLD = -0.3  # neighbours whose normals differ by more than ~107 degrees


def _neighbours(f):
    """Pairs of triangles sharing an edge that is used exactly twice."""
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1).astype(np.int64)
    fid = np.tile(np.arange(len(f)), 3)
    key = e[:, 0] * (int(f.max()) + 1) + e[:, 1]
    order = np.argsort(key, kind="stable")
    k, fid = key[order], fid[order]
    same = k[1:] == k[:-1]
    twice = same.copy()
    twice[1:] &= ~same[:-1]
    twice[:-1] &= ~same[1:]
    i = np.flatnonzero(twice)
    return fid[i], fid[i + 1]


def _areas(mesh):
    t = mesh.vertices[mesh.faces]
    return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) / 2


def folded_faces(mesh: Mesh, max_area: float = 3.0) -> np.ndarray:
    """Triangles of small patches turned over against the surface around them. The surface is cut along
    its sharp folds; a small piece this separates is a fold, the two sides of a real thin edge (a
    crown margin) are large pieces and are left alone."""
    f = mesh.faces
    if len(f) < 4:
        return np.zeros(0, int)
    a, b = _neighbours(f)
    n, area = mesh.face_normals(), _areas(mesh)
    ok = (area[a] > 1e-9) & (area[b] > 1e-9)
    sharp = ok & (np.einsum("ij,ij->i", n[a], n[b]) < FOLD)
    if not sharp.any():
        return np.zeros(0, int)
    keep = ~sharp
    g = coo_matrix((np.ones(keep.sum()), (a[keep], b[keep])), shape=(len(f), len(f)))
    _, lab = connected_components(g, directed=False)
    size = np.bincount(lab, weights=area)
    whole = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(f), len(f))), directed=False)[1]
    total = np.bincount(whole, weights=area)[whole]
    touched = np.zeros(lab.max() + 1, bool)
    touched[lab[a[sharp]]] = touched[lab[b[sharp]]] = True
    return np.flatnonzero(touched[lab] & (size[lab] < np.minimum(max_area, 0.05 * total)))


def _box_pairs(lo, hi, chunk=1_000_000):
    """Pairs of overlapping boxes, by grids of growing cell size (long slivers go to coarse grids)."""
    ext = (hi - lo).max(1)
    base = max(float(np.median(ext)) * 1.5, 1e-6)
    level = np.maximum(np.ceil(np.log(np.maximum(ext / base, 1e-9)) / np.log(4.0)), 0).astype(int)
    origin = lo.min(0)
    for k in np.unique(level):
        cell = base * 4.0 ** k
        ids = np.flatnonzero(level <= k)
        i0 = ((lo[ids] - origin) / cell).astype(np.int64)
        i1 = ((hi[ids] - origin) / cell).astype(np.int64)
        dims = i1.max(0) + 2
        # each box covers at most 2 cells a side at its own or a coarser level
        cells, who = [], []
        for d in np.ndindex(2, 2, 2):
            c = i0 + d
            in_ = (c <= i1).all(1)
            cells.append((c[in_, 0] * dims[1] + c[in_, 1]) * dims[2] + c[in_, 2])
            who.append(ids[in_])
        cells, who = np.concatenate(cells), np.concatenate(who)
        order = np.argsort(cells, kind="stable")
        cells, who = cells[order], who[order]
        own = np.flatnonzero(level[who] == k)
        start = np.searchsorted(cells, cells[own], "left")
        count = np.searchsorted(cells, cells[own], "right") - start
        cum = np.cumsum(count)
        s = 0
        while s < len(own):
            e = max(int(np.searchsorted(cum, (cum[s - 1] if s else 0) + chunk, "right")), s + 1)
            c = count[s:e]
            first = np.repeat(own[s:e], c)
            run = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
            second = np.repeat(start[s:e], c) + run
            p, q = who[first], who[second]
            use = (level[q] < k) | (p < q)
            p, q, cc = p[use], q[use], cells[first][use]
            olo, ohi = np.maximum(lo[p], lo[q]), np.minimum(hi[p], hi[q])
            use = (olo <= ohi).all(1)
            p, q, cc = p[use], q[use], cc[use]
            i = ((olo[use] - origin) / cell).astype(np.int64)  # count a pair only in one cell
            use = (i[:, 0] * dims[1] + i[:, 1]) * dims[2] + i[:, 2] == cc
            yield p[use], q[use]
            s = e


def intersecting_faces(mesh: Mesh, tol: float = 0.002, part=None) -> np.ndarray:
    """Triangles that pass through another triangle of the mesh (deeper than ``tol`` mm).
    ``part``: a number per triangle; only triangles of the same part are compared."""
    v, f = mesh.vertices, mesh.faces
    if len(f) < 4:
        return np.zeros(0, int)
    t = v[f]
    n, area = mesh.face_normals(), _areas(mesh)
    good = np.flatnonzero(area > 1e-7)
    lo, hi = t[good].min(1), t[good].max(1)
    bad = np.zeros(len(f), bool)
    for p, q in _box_pairs(lo, hi):
        p, q = good[p], good[q]
        if part is not None:
            same = part[p] == part[q]
            p, q = p[same], q[same]
        for turn in (False, True):  # both must reach through the other's plane
            x, y = (q, p) if turn else (p, q)
            d = np.einsum("ijk,ik->ij", t[y] - t[x][:, :1], n[x])
            use = (d.max(1) > tol) & (d.min(1) < -tol)
            p, q = p[use], q[use]
            if not len(p):
                break
        if not len(p):
            continue
        shared = (f[p][:, :, None] == f[q][:, None, :]).sum((1, 2))
        p, q = p[shared < 2], q[shared < 2]
        hit = np.zeros(len(p), bool)
        for x, y in ((p, q), (q, p)):  # an edge of one through the inside of the other
            a, e1, e2 = t[y][:, 0], t[y][:, 1] - t[y][:, 0], t[y][:, 2] - t[y][:, 0]
            for i in range(3):
                o, d = t[x][:, i], t[x][:, (i + 1) % 3] - t[x][:, i]
                h = np.cross(d, e2)
                det = np.einsum("ij,ij->i", e1, h)
                inv = 1.0 / np.where(np.abs(det) < 1e-14, np.inf, det)
                s = o - a
                u = np.einsum("ij,ij->i", s, h) * inv
                qv = np.cross(s, e1)
                w = np.einsum("ij,ij->i", d, qv) * inv
                r = np.einsum("ij,ij->i", e2, qv) * inv
                eps = 1e-4
                hit |= (np.abs(det) > 1e-14) & (u > eps) & (w > eps) & (u + w < 1 - eps) & (r > eps) & (r < 1 - eps)
        bad[p[hit]] = bad[q[hit]] = True
    return np.flatnonzero(bad)


def grow(mesh: Mesh, sel: np.ndarray, rings: int = 1) -> np.ndarray:
    """Selection mask with its neighbouring triangles."""
    sel = np.asarray(sel, bool).copy()
    for _ in range(rings):
        vm = np.zeros(mesh.n_vertices, bool)
        vm[mesh.faces[sel].ravel()] = True
        sel |= vm[mesh.faces].any(1)
    return sel


def _loop_edges(mesh, loop):
    p = list(map(tuple, np.round(mesh.vertices[loop], 6)))
    return {frozenset((a, b)) for a, b in zip(p, p[1:] + p[:1])}


def _open_edges(mesh):
    from .model_builder import boundary_loops

    out = set()
    for lp in boundary_loops(mesh.faces) if mesh.n_faces else []:
        out |= _loop_edges(mesh, lp)
    return out


def rebuild(mesh: Mesh, sel: np.ndarray, way: str = "smooth") -> tuple[Mesh, int]:
    """Remove the selected triangles and close the holes this makes with a smooth new surface.
    Openings the model already had stay open, also when the selection touches their edge. ``way``: "smooth" (continues the shape around it), "bent"
    (for narrow or twisted places) or "tight" (the same, not smoothed). Returns (mesh, holes closed)."""
    from .model_builder import boundary_loops
    from .repair import fill_holes, remove_dangling_faces

    old = _open_edges(mesh)
    out = remove_dangling_faces(mesh.remove_faces(np.asarray(sel, bool)))
    loops = [lp for lp in boundary_loops(out.faces) if not _loop_edges(out, lp) & old]
    if not loops:
        return out, 0
    if way == "smooth" or max(len(lp) for lp in loops) > 220:
        out, n, _ = fill_holes(out, only=loops)
        return out, n
    from .repair import _patch_bent, fair_smooth, fair_vertices

    v, f, c = [out.vertices], [out.faces], [out.colors] if out.colors is not None else None
    k = out.n_vertices
    for lp in loops:
        got = _patch_bent(out.vertices, out.faces, lp)
        if got is None:
            return mesh, 0
        new, tris = got
        v.append(new)
        f.append(np.concatenate([np.asarray(lp), k + np.arange(len(new))])[tris][:, _winding(out.faces, lp)])
        if c is not None:
            c.append(np.tile(out.colors[lp].mean(0).round().astype(np.uint8), (len(new), 1)))
        k += len(new)
    allv, allf = np.vstack(v), np.vstack(f)
    if way == "bent":
        free = np.arange(k) >= out.n_vertices
        allv = fair_smooth(fair_vertices(allv, allf, free, 30), allf, free)
    return Mesh(allv, allf, np.vstack(c) if c is not None else None), len(loops)


def _winding(faces, loop):
    """Column order that makes a patch running along the loop face the same way as the mesh."""
    a, b = int(loop[0]), int(loop[1])
    ab = any(((faces[:, i] == a) & (faces[:, (i + 1) % 3] == b)).any() for i in range(3))
    return [2, 1, 0] if ab else [0, 1, 2]


def _open_or_bad(mesh):
    f = mesh.faces.astype(np.int64)
    e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
    return int((np.unique(e[:, 0] * (mesh.n_vertices + 1) + e[:, 1], return_counts=True)[1] != 2).sum())


def heal(mesh: Mesh, faces: np.ndarray, max_size: float = 8.0) -> tuple[Mesh, bool]:
    """Rebuild the area of one defect (``faces``), taking more of the surroundings until neither
    folds nor crossings are left there. Nothing is changed when that does not succeed."""
    f = mesh.faces
    p = mesh.vertices[f[faces]].reshape(-1, 3)
    if np.linalg.norm(p.max(0) - p.min(0)) > max_size:
        return mesh, False
    # work on the neighbourhood only
    lo, hi = p.min(0) - 3.0, p.max(0) + 3.0
    tri = mesh.vertices[f]
    near = ((tri.max(1) >= lo) & (tri.min(1) <= hi)).all(1)
    ids = np.flatnonzero(near)
    used, inv = np.unique(f[ids], return_inverse=True)
    k = np.arange(len(used))  # the colours carry the vertex numbers through the operations
    part = Mesh(mesh.vertices[used], inv.reshape(-1, 3),
                np.column_stack([k & 255, (k >> 8) & 255, (k >> 16) & 255]).astype(np.uint8))
    sel0 = np.isin(ids, faces)
    before = len(np.union1d(folded_faces(part), intersecting_faces(part)))
    edges = _open_or_bad(part)
    for rings in range(5):
        sel = grow(part, sel0, rings)
        if sel.sum() > 0.6 * len(sel):
            break
        rest = part.keep_faces(~grow(part, sel, 1))
        outside = len(np.union1d(folded_faces(rest), intersecting_faces(rest))) if rest.n_faces else 0
        for way in ("smooth", "bent", "tight"):
            try:
                new, _n = rebuild(part, sel, way)
            except Exception:  # noqa: BLE001 - a hole that cannot be closed: take a larger area
                continue
            if not _n or _open_or_bad(new) > edges:
                continue
            left = len(np.union1d(folded_faces(new), intersecting_faces(new)))
            if left > outside or left >= before:
                continue
            whole = _put_back(mesh, near, used, part, new)
            if _open_or_bad(whole) <= _open_or_bad(mesh):
                return whole, True
    return mesh, False


def _put_back(mesh, near, used, part, new):
    """The mesh with the triangles of ``near`` replaced by the piece ``new``."""
    from scipy.spatial import cKDTree

    c = new.colors.astype(np.int64)
    k = np.minimum(c[:, 0] + (c[:, 1] << 8) + (c[:, 2] << 16), len(used) - 1)
    old = (part.vertices[k] == new.vertices).all(1)
    ids = np.empty(new.n_vertices, dtype=np.int64)
    ids[old] = used[k[old]]
    ids[~old] = mesh.n_vertices + np.arange((~old).sum())
    colors = None
    if mesh.colors is not None:
        colors = mesh.colors
        if (~old).any():
            near_v = used[cKDTree(part.vertices).query(new.vertices[~old])[1]]
            colors = np.vstack([colors, colors[near_v]])
    out = Mesh(np.vstack([mesh.vertices, new.vertices[~old]]), np.vstack([mesh.faces[~near], ids[new.faces]]), colors)
    return out.keep_faces(np.ones(out.n_faces, bool))  # drops unused points


def unfold(mesh: Mesh, only=None, passes: int = 60) -> Mesh:
    """Undo folds without removing surface: the edge between a folded triangle and a neighbour is turned
    when that makes the folded area smaller, and a point with only three triangles that lies outside
    them is dropped. No point moves. Enough for thin slits next to a seam. ``only(centroids)``: mask."""
    v = mesh.vertices
    f = mesh.faces.copy()

    def cross(t):
        return np.cross(v[t[1]] - v[t[0]], v[t[2]] - v[t[0]]) / 2

    def folded_area(ts, want):
        total = 0.0
        for t in ts:
            n = cross(t)
            ln = float(np.linalg.norm(n))
            if ln < 1e-10 or n @ want < 0.2 * ln:
                total += ln + 1e-9
        return total

    for _ in range(passes):
        bad = folded_faces(Mesh(v, f))
        if only is not None and len(bad):
            bad = bad[only(v[f[bad]].mean(1))]
        if not len(bad):
            break
        near = np.zeros(len(v), bool)
        near[f[bad].ravel()] = True
        near[f[near[f].any(1)].ravel()] = True
        ids = np.flatnonzero(near[f].any(1))
        is_bad = np.zeros(len(f), bool)
        is_bad[bad] = True
        owner, fan = {}, {}
        up = np.zeros((len(v), 3))  # which way the sound triangles around a point face
        for k in ids.tolist():
            t = f[k].tolist()
            n = None if is_bad[k] else cross(t)
            for i in range(3):
                owner.setdefault(frozenset((t[i], t[(i + 1) % 3])), []).append(k)
                fan.setdefault(t[i], []).append(k)
                if n is not None:
                    up[t[i]] += n
        busy, drop, done = set(), [], 0
        for k in bad.tolist():
            if k in busy:
                continue
            t = f[k].tolist()
            best = None
            for i in range(3):
                a, b, p = t[i], t[(i + 1) % 3], t[(i + 2) % 3]
                three = fan[p]
                if len(three) == 3 and not busy & set(three):  # drop p: its three triangles become one
                    others = {x for q in three for x in f[q].tolist()} - {p}
                    c = next((x for x in others if x not in (a, b)), None)
                    if len(others) == 3 and all(len(owner[frozenset((p, x))]) == 2 for x in others):
                        want = up[a] + up[b] + up[c]
                        want = want / (np.linalg.norm(want) + 1e-15)
                        gain = folded_area(f[three], want) - folded_area([(a, b, c)], want)
                        if gain > 1e-10 and (best is None or gain > best[0]):
                            best = (gain, three, [(a, b, c)])
                both = owner[frozenset((a, b))]
                if len(both) != 2:
                    continue
                u = both[0] if both[1] == k else both[1]
                if u in busy or u == k:
                    continue
                tu = f[u].tolist()
                c = next(x for x in tu if x not in (a, b))
                if c == p or frozenset((p, c)) in owner:
                    continue
                if not any(tu[j] == b and tu[(j + 1) % 3] == a for j in range(3)):
                    continue  # not wound the same way round
                want = up[a] + up[b] + up[c] + up[p]
                want = want / (np.linalg.norm(want) + 1e-15)
                new = [(a, c, p), (c, b, p)]
                gain = folded_area([t, tu], want) - folded_area(new, want)
                if gain > 1e-10 and (best is None or gain > best[0]):
                    best = (gain, [k, u], new)
            if best is None:
                continue
            _, old, new = best
            for q, t2 in zip(old, new):
                f[q] = t2
            drop += old[len(new):]
            around = {x for q in old + [k] for x in f[q].tolist()}
            for x in around:  # leave the neighbourhood alone until the next pass
                busy |= set(fan.get(x, ()))
            done += 1
        if drop:
            f = np.delete(f, drop, axis=0)
        if not done:
            break
    out = Mesh(v, f, mesh.colors).keep_faces(np.ones(len(f), bool))

    def total(m):
        return _areas(m)[folded_faces(m)].sum()

    return out if total(out) < total(mesh) else mesh


def heal_all(mesh: Mesh, progress=lambda t: None, near: np.ndarray | None = None, rounds: int = 3,
             seconds: float = 60.0) -> Mesh:
    """Rebuild every fold and small crossing (``near``: only within 2 mm of these points).
    Separate parts that pass through each other are left alone; stops after ``seconds``."""
    import time

    from scipy.spatial import cKDTree

    from .inspect_mesh import _clusters

    tree = cKDTree(near) if near is not None and len(near) else None
    end = time.monotonic() + seconds
    mesh = unfold(mesh, None if tree is None else lambda c: tree.query(c)[0] < 2.0)
    for _ in range(rounds):
        bad = np.union1d(folded_faces(mesh), intersecting_faces(mesh, part=mesh.connected_components()[1]))
        if tree is not None and len(bad):
            bad = bad[tree.query(mesh.face_centroids()[bad])[0] < 2.0]
        if not len(bad):
            break
        cen = mesh.face_centroids()[bad]
        spots = [mesh.vertices[mesh.faces[bad[g]]].reshape(-1, 3, 3) for g in _clusters(cen, 1.0)]
        done = 0
        for k, tris in enumerate(spots[:300]):
            progress(f"Rebuilding folded / crossing triangles {k + 1}/{len(spots)}")
            if time.monotonic() > end:
                return mesh
            ids = _find(mesh, tris)
            if not len(ids):
                continue
            mesh, ok = heal(mesh, ids)
            done += ok
            c = tris.mean(1)
            cell = np.floor((c - c.min(0)) / 2.5).astype(int)
            pieces = np.unique(cell, axis=0)
            if not ok and len(pieces) > 1:  # a long row of defects: piece by piece
                for q in pieces:
                    if time.monotonic() > end:
                        return mesh
                    ids = _find(mesh, tris[(cell == q).all(1)])
                    if len(ids):
                        mesh, ok = heal(mesh, ids)
                        done += ok
        if not done:
            break
    return mesh


def _find(mesh, tris):
    """Indices of the triangles with exactly these corners (the mesh was renumbered meanwhile)."""
    from scipy.spatial import cKDTree

    c = tris.mean(1)
    d, i = cKDTree(mesh.face_centroids()).query(c)
    return np.unique(i[d < 1e-9])


# ---------------------------------------------------------------- closing a hole that is not flat
def patch_loop(p: np.ndarray, side: np.ndarray | None = None, refine: bool = True, taken=()):
    """Triangulate a closed loop of points in space (narrow, bent or twisted holes): the surface with
    the least area and the gentlest bends, over the triangles next to the hole too. ``side``: for each
    loop edge i -> i+1 the normal of the triangle on its other side, facing as the patch should.
    ``taken``: pairs of loop points already joined by an edge of the model (not to be joined again).
    Returns (new points, triangles); triangles run i -> i+1 along the loop."""
    n = len(p)
    cost = np.full((n, n), np.inf)
    via = np.zeros((n, n), int)
    nrm = np.zeros((n, n, 3))
    i = np.arange(n - 1)
    cost[i, i + 1] = 0.0
    seg = np.linalg.norm(p - np.roll(p, -1, 0), axis=1).mean() ** 2 * 0.5
    if side is not None:
        nrm[i, i + 1] = side[i]

    blocked = np.zeros((n, n), bool)
    for a, b in taken:
        if 1 < abs(a - b) < n - 1:
            blocked[min(a, b), max(a, b)] = True

    def bend(a, b):
        known = np.abs(b).sum(-1) > 0
        return np.where(known, (1.0 - (a * b).sum(-1)) ** 2, 0.0)

    for gap in range(2, n):
        i = np.arange(n - gap)
        k = i + gap
        m = i[:, None] + np.arange(1, gap)[None, :]
        a, b, c = p[i][:, None], p[m], p[k][:, None]
        cr = np.cross(b - a, c - a)
        ln = np.linalg.norm(cr, axis=2)
        t = cr / (ln[..., None] + 1e-15)
        w = cost[i[:, None], m] + cost[m, k[:, None]] + ln / 2
        w = w + 2.0 * seg * (bend(t, nrm[i[:, None], m]) + bend(t, nrm[m, k[:, None]])) + (ln < 1e-9) * seg
        if gap == n - 1 and side is not None:
            w = w + 2.0 * seg * bend(t, side[n - 1][None, None])
        j = np.argmin(w, 1)
        cost[i, k], via[i, k], nrm[i, k] = w[i, j], m[i, j], t[i, j]
        cost[i, k] += np.where(blocked[i, k], 1e6, 0.0)
    tris, stack = [], [(0, n - 1)]
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        m = int(via[a, b])
        tris.append((a, m, b))
        stack += [(a, m), (m, b)]
    if not refine or n < 5:
        return np.zeros((0, 3)), np.array(tris)
    return _refine_patch(p, tris)


def _refine_patch(p, tris, rounds=6):
    """Add points inside large triangles and flip edges, so the patch is about as fine as its border."""
    pts = [q for q in p]
    n = len(p)
    size = list((np.linalg.norm(p - np.roll(p, -1, 0), axis=1) + np.linalg.norm(p - np.roll(p, 1, 0), axis=1)) / 2)
    tris = [list(t) for t in tris]
    border = {frozenset((i, (i + 1) % n)) for i in range(n)}
    for _ in range(rounds):
        out, added = [], False
        for t in tris:
            q = np.array([pts[x] for x in t])
            c, s = q.mean(0), float(np.mean([size[x] for x in t]))
            if min(np.linalg.norm(q - c, axis=1)) > 0.8 * s and len(pts) < n + 1500:
                k = len(pts)
                pts.append(c)
                size.append(s)
                out += [[t[0], t[1], k], [t[1], t[2], k], [t[2], t[0], k]]
                added = True
            else:
                out.append(t)
        tris = out
        _flip(pts, tris, border)
        if not added:
            break
    return np.array(pts[n:]).reshape(-1, 3), np.array(tris)


def _flip(pts, tris, border):
    def angle(a, b, c):  # at a
        u, w = pts[b] - pts[a], pts[c] - pts[a]
        return np.arccos(np.clip(u @ w / (np.linalg.norm(u) * np.linalg.norm(w) + 1e-15), -1, 1))

    def normal(a, b, c):
        x = np.cross(pts[b] - pts[a], pts[c] - pts[a])
        return x / (np.linalg.norm(x) + 1e-15)

    for _ in range(4):
        edge = {}
        for k, t in enumerate(tris):
            for i in range(3):
                edge.setdefault(frozenset((t[i], t[(i + 1) % 3])), []).append(k)
        busy, flipped = set(), 0
        for e, ks in edge.items():
            if e in border or len(ks) != 2 or busy & set(ks):
                continue
            t1, t2 = tris[ks[0]], tris[ks[1]]
            c = next(x for x in t1 if x not in e)
            d = next(x for x in t2 if x not in e)
            if c == d or frozenset((c, d)) in edge:
                continue
            i = t1.index(c)
            a, b = t1[(i + 1) % 3], t1[(i + 2) % 3]  # t1 = c a b, t2 = d b a
            if angle(c, a, b) + angle(d, a, b) <= np.pi + 1e-6:
                continue
            n1, n2 = normal(c, a, d), normal(c, d, b)
            if n1 @ n2 < 0.2 or n1 @ normal(c, a, b) < 0.2:
                continue
            tris[ks[0]], tris[ks[1]] = [c, a, d], [c, d, b]
            busy |= set(ks)
            flipped += 1
        if not flipped:
            break
