"""Scan repair: fill holes with a smooth patch, smooth the scan's open edge."""
from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, diags

from .mesh import Mesh


def vertex_adjacency(n: int, faces: np.ndarray) -> csr_matrix:
    f = faces
    rows = np.concatenate([f[:, 0], f[:, 1], f[:, 2], f[:, 1], f[:, 2], f[:, 0]])
    cols = np.concatenate([f[:, 1], f[:, 2], f[:, 0], f[:, 0], f[:, 1], f[:, 2]])
    a = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    a.data[:] = 1.0
    return a


def loop_size(v: np.ndarray, loop) -> float:
    """Size of a hole: diagonal of its bounding box (mm)."""
    p = v[loop]
    return float(np.linalg.norm(p.max(0) - p.min(0)))


def _patch_delaunay(v, loop, constrained=True):
    """Triangulate a hole: boundary points + interior grid points, Delaunay in the hole's plane.
    Returns (new_points, triangles) where triangle ids < len(loop) refer to loop positions."""
    from vtkmodules.vtkCommonCore import vtkPoints
    from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
    from vtkmodules.vtkFiltersCore import vtkDelaunay2D
    from vtkmodules.util.numpy_support import vtk_to_numpy

    from .selection import points_in_polygon, segment_distance

    p = v[loop]
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    e1, e2 = vt[0], vt[1]
    xy = np.stack([(p - c) @ e1, (p - c) @ e2], 1)
    order = np.arange(len(loop))
    area = 0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1])
    if area < 0:  # Delaunay2D keeps the inside of counter-clockwise boundaries
        order = order[::-1]
    h = float(np.mean(np.linalg.norm(p - np.roll(p, -1, 0), axis=1)))
    lo, hi = xy.min(0), xy.max(0)
    if not _is_simple(xy):  # seen from above the outline crosses itself: a flat triangulation cannot work
        return None
    h = max(h, float(np.sqrt(np.prod(hi - lo) / 20000)))  # tiny edges around a large hole: not millions of points
    gx = np.arange(lo[0] + h / 2, hi[0], h)
    gy = np.arange(lo[1] + h / 2, hi[1], h * np.sqrt(3) / 2)
    pts = []
    for k, yy in enumerate(gy):
        xs = gx + (h / 2 if k % 2 else 0)
        pts.append(np.stack([xs, np.full(len(xs), yy)], 1))
    grid = np.vstack(pts) if pts else np.zeros((0, 2))
    if len(grid):
        grid = grid[points_in_polygon(grid, xy)]
    if len(grid):
        dmin = np.full(len(grid), np.inf)
        for i in range(len(xy)):
            dmin = np.minimum(dmin, segment_distance(grid, xy[i], xy[(i + 1) % len(xy)]))
        grid = grid[dmin > 0.6 * h]
    allxy = np.vstack([xy, grid])
    vp = vtkPoints()
    vp.SetDataTypeToDouble()
    for x, y in allxy:
        vp.InsertNextPoint(x, y, 0.0)
    pd = vtkPolyData()
    pd.SetPoints(vp)
    poly = vtkCellArray()
    poly.InsertNextCell(len(order))
    for i in order:
        poly.InsertCellPoint(int(i))
    src = vtkPolyData()
    src.SetPoints(vp)
    src.SetPolys(poly)
    d = vtkDelaunay2D()
    d.SetInputData(pd)
    if constrained:
        d.SetSourceData(src)
    d.Update()
    out = d.GetOutput()
    if out.GetNumberOfPolys() == 0:
        return None
    tris = vtk_to_numpy(out.GetPolys().GetConnectivityArray()).reshape(-1, 3)
    if not constrained:  # keep the triangles inside the hole outline
        cen = allxy[tris].mean(1)
        tris = tris[points_in_polygon(cen, xy)]
    # Delaunay2D does not keep a consistent winding: make every triangle counter-clockwise
    t = allxy[tris]
    area2 = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
    tris = np.where((area2 < 0)[:, None], tris[:, ::-1], tris)
    new3d = c + grid[:, :1] * e1 + grid[:, 1:2] * e2
    return new3d, tris


def _is_simple(xy) -> bool:
    """No two sides of the closed polygon cross and no two corners coincide."""
    n = len(xy)
    if n > 3000:
        return True  # not checked (memory)
    a, b = xy, np.roll(xy, -1, 0)
    d = b - a
    if (np.abs(d).max(1) < 1e-9).any():
        return False

    def side(p):  # on which side of every line a-b (rows) the points p (columns) are
        return d[:, None, 0] * (p[None, :, 1] - a[:, None, 1]) - d[:, None, 1] * (p[None, :, 0] - a[:, None, 0])

    apart = side(a) * side(b) < 0
    return not (apart & apart.T).any()


def _is_disk_patch(faces, loop) -> bool:
    """The patch's open edges must be exactly the hole's edges, each interior edge used twice."""
    if len(faces) == 0:
        return False
    e = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]]), 1)
    uniq, cnt = np.unique(e, axis=0, return_counts=True)
    if (cnt > 2).any():
        return False
    open_edges = {tuple(x) for x in uniq[cnt == 1]}
    lp = np.asarray(loop)
    hole_edges = {tuple(sorted((int(a), int(b)))) for a, b in zip(lp, np.roll(lp, -1))}
    return open_edges == hole_edges


def _patch_bent(mesh_v, mesh_f, loop):
    """Patch for a hole that is not flat (see heal.patch_loop)."""
    from .heal import patch_loop

    loop = np.asarray(loop)
    nxt = np.roll(loop, -1)
    near = np.zeros(len(mesh_v), bool)
    near[loop] = True
    f = mesh_f[near[mesh_f].sum(1) >= 2]
    owner = {}
    for k, t in enumerate(f.tolist()):
        for i in range(3):
            owner[(t[i], t[(i + 1) % 3])] = k
    q = mesh_v[f]
    n = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-15
    side = np.zeros((len(loop), 3))
    for i, (a, b) in enumerate(zip(loop.tolist(), nxt.tolist())):
        if (b, a) in owner:  # the patch will run a -> b here
            side[i] = n[owner[(b, a)]]
        elif (a, b) in owner:
            side[i] = -n[owner[(a, b)]]
    try:
        at = {int(x): i for i, x in enumerate(loop)}
        taken = [(at[a], at[b]) for a, b in owner if a in at and b in at]
        return patch_loop(mesh_v[loop], side, taken=taken)
    except Exception:  # noqa: BLE001
        return None


def fill_hole(mesh_v: np.ndarray, mesh_f: np.ndarray, loop, colors=None):
    """Patch one boundary loop. Returns (new_vertices, new_faces_global, new_colors)."""
    n0 = len(mesh_v)
    m = len(loop)
    loop = np.asarray(loop)
    res = None
    if m > 3:
        for constrained in (True, False):
            try:
                cand = _patch_delaunay(mesh_v, loop, constrained)
            except Exception:  # noqa: BLE001
                cand = None
            if cand is None:
                continue
            new3d, tris = cand
            gid = np.concatenate([loop, n0 + np.arange(len(new3d))])
            faces = gid[tris]
            if _is_disk_patch(faces, loop):
                res = cand
                break
    if res is None and 3 <= m <= 220:  # narrow, bent or twisted: a flat triangulation does not work
        cand = _patch_bent(mesh_v, mesh_f, loop)
        if cand is not None:
            new3d, tris = cand
            faces = np.concatenate([loop, n0 + np.arange(len(new3d))])[tris]
            if _is_disk_patch(faces, loop):
                res = cand
    if res is None:
        new3d = mesh_v[loop].mean(0)[None]
        faces = np.stack([np.roll(loop, -1), loop, np.full(m, n0)], 1)
    else:
        # orientation: the mesh has a->b on this edge, the patch must have b->a
        a, b = int(loop[0]), int(loop[1])
        has_ab = np.any((faces[:, 0] == a) & (faces[:, 1] == b) | (faces[:, 1] == a) & (faces[:, 2] == b) |
                        (faces[:, 2] == a) & (faces[:, 0] == b))
        if has_ab:
            faces = faces[:, ::-1]
    new_colors = None
    if colors is not None:
        new_colors = np.tile(colors[loop].mean(0).round().astype(np.uint8), (len(new3d), 1))
    return new3d, faces, new_colors


def fair_vertices(v: np.ndarray, faces: np.ndarray, free: np.ndarray, iterations: int = 200) -> np.ndarray:
    """Move the ``free`` vertices to the average of their neighbours (smooth membrane)."""
    if not free.any():
        return v
    a = vertex_adjacency(len(v), faces)
    deg = np.asarray(a.sum(1)).ravel()
    deg[deg == 0] = 1
    w = diags(1.0 / deg) @ a
    v = v.copy()
    idx = np.nonzero(free)[0]
    sub = w[idx]
    for _ in range(iterations):
        v[idx] = sub @ v
    return v


def fair_smooth(v: np.ndarray, faces: np.ndarray, free: np.ndarray, tension: float = 0.1) -> np.ndarray:
    """Place the ``free`` vertices on the smoothest surface that continues the fixed surface around
    them (bi-Laplacian / thin plate): slope and curvature carry on across the patch border, so a
    filled hole follows the shape around it instead of bulging or sagging."""
    from scipy.sparse.linalg import spsolve

    if not free.any():
        return v
    a = vertex_adjacency(len(v), faces)
    # work on the patch and three rings of fixed neighbours around it
    region = free.copy()
    for _ in range(3):
        region |= np.asarray(a[region].sum(0)).ravel() > 0
    idx = np.flatnonzero(region)
    sub = a[idx][:, idx]
    deg = np.asarray(sub.sum(1)).ravel()
    deg[deg == 0] = 1
    lap = diags(np.ones(len(idx))) - diags(1.0 / deg) @ sub  # uniform Laplacian
    l2 = (lap @ lap + tension * lap).tocsr()  # thin plate with a little tension: no overshoot
    f_loc = free[idx]
    A = l2[f_loc][:, f_loc].tocsc()
    B = l2[f_loc][:, ~f_loc]
    out = v.copy()
    try:
        x = np.column_stack([spsolve(A, -(B @ v[idx][~f_loc][:, k])) for k in range(3)])
    except Exception:  # noqa: BLE001 - singular system (tiny patch): fall back to the membrane
        return fair_vertices(v, faces, free)
    if not np.isfinite(x).all():
        return fair_vertices(v, faces, free)
    out[idx[f_loc]] = x
    return out


def remove_dangling_faces(mesh: Mesh) -> Mesh:
    """Drop loose triangles that share no edge with the rest (left over around holes)."""
    for _ in range(5):
        f = mesh.faces
        e = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), 1)
        _, inv, cnt = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        shared = (cnt[inv.reshape(-1)] > 1).reshape(3, -1).T
        lone = ~shared.any(1)
        if not lone.any() or lone.all():
            break
        mesh = mesh.keep_faces(~lone)
    return mesh


def fill_holes(mesh: Mesh, max_size: float | None = None, keep: list[int] | None = None, only=None):
    """Fill boundary loops smaller than ``max_size`` (mm, bounding diagonal); never the loop ``keep``.
    Returns (new mesh, filled count, remaining open loops)."""
    from .model_builder import boundary_loops

    mesh = remove_dangling_faces(mesh)
    loops = boundary_loops(mesh.faces)
    if keep is not None:  # the kept edge may have changed indices: keep the largest loop
        keep = max(loops, key=lambda lp: loop_size(mesh.vertices, lp)) if loops else None
    keep_set = set(keep or [])
    v = mesh.vertices
    colors = mesh.colors
    new_v, new_f, new_c = [v], [mesh.faces], [colors] if colors is not None else None
    n = len(v)
    filled = 0
    remaining = 0
    if only is not None:  # fill just these loops (vertex sets), whatever their size
        wanted = [set(o) for o in only]
        loops = [lp for lp in loops if any(set(lp) == w for w in wanted)]
        keep_set, max_size = set(), None
    for lp in loops:
        if keep_set & set(lp):
            remaining += 1
            continue
        if max_size is not None and loop_size(v, lp) > max_size:
            remaining += 1
            continue
        nv, nf, nc = fill_hole(np.vstack(new_v), np.vstack(new_f), lp, colors)
        new_v.append(nv)
        new_f.append(nf)
        if new_c is not None:
            new_c.append(nc)
        n += len(nv)
        filled += 1
    if not filled:
        return mesh, 0, remaining
    allv = np.vstack(new_v)
    allf = np.vstack(new_f)
    free = np.zeros(len(allv), bool)
    free[len(v):] = True
    allv = fair_vertices(allv, allf, free)  # a good start, then the smooth continuation
    allv = fair_smooth(allv, allf, free)
    out = Mesh(allv, allf, np.vstack(new_c) if new_c is not None else None)
    return out, filled, remaining


def smooth_open_edge(mesh: Mesh, loop, distance: float) -> Mesh:
    """Smooth the scan's open edge (and blend a band of ``distance`` mm next to it)."""
    if distance <= 0 or len(loop) < 8:
        return mesh
    v = mesh.vertices.copy()
    L = np.asarray(loop)
    p = v[L]
    h = float(np.mean(np.linalg.norm(p - np.roll(p, -1, 0), axis=1))) or 1.0
    iters = int(np.clip(3 * distance / h, 2, 200))
    for _ in range(iters):  # Taubin smoothing along the edge (does not shrink the outline)
        p = p + 0.5 * (0.5 * (np.roll(p, 1, 0) + np.roll(p, -1, 0)) - p)
        p = p - 0.53 * (0.5 * (np.roll(p, 1, 0) + np.roll(p, -1, 0)) - p)
    v[L] = p
    # blend: vertices close to the edge move towards their neighbours' average, less the further away
    a = vertex_adjacency(len(v), mesh.faces)
    edge_len = float(np.mean(np.linalg.norm(v[mesh.faces[:, 0]] - v[mesh.faces[:, 1]], axis=1))) or 1.0
    rings = int(np.clip(distance / edge_len, 1, 30))
    ring = np.full(len(v), -1)
    ring[L] = 0
    front = np.zeros(len(v), bool)
    front[L] = True
    for r in range(1, rings + 1):
        nb = (a @ front.astype(float)) > 0
        new = nb & (ring < 0)
        ring[new] = r
        front = new
    deg = np.asarray(a.sum(1)).ravel()
    deg[deg == 0] = 1
    w = diags(1.0 / deg) @ a
    band = np.nonzero(ring > 0)[0]
    weight = (1.0 - ring[band] / (rings + 1.0))[:, None]
    sub = w[band]
    for _ in range(4):
        v[band] = v[band] + 0.6 * weight * (sub @ v - v[band])
    return Mesh(v, mesh.faces, mesh.colors)


def _loop_frame(v, loop):
    """(centre, unit normal, 2D coordinates) of a boundary loop's best-fit plane."""
    p = v[loop]
    c = p.mean(0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    n = vt[2]
    t, u = vt[0], vt[1]
    return c, n, np.stack([(p - c) @ t, (p - c) @ u], 1), (t, u)


def _inside(pt2, poly):
    x, y = pt2
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, np.roll(poly, -1, 0)):
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def fill_in_selection(mesh: Mesh, selected: np.ndarray, clearance: float = 1.0):
    """Close the hole(s) inside the selected area only.

    Open holes that touch the selection are filled, whatever their size. When there is none (a closed
    model, e.g. a crown with a screw channel) the selected area is removed and the openings this
    makes are closed: an opening inside another one (the channel) is first cut back until it lies at
    least ``clearance`` mm under the outer one, then both are capped, so the model stays closed.
    Returns (mesh, number of holes closed)."""
    from .model_builder import boundary_loops

    selected = np.asarray(selected, bool)
    if not selected.any():
        return mesh, 0
    loops = boundary_loops(mesh.faces) if mesh.n_faces else []
    sel_v = np.zeros(mesh.n_vertices, bool)
    sel_v[mesh.faces[selected].ravel()] = True
    touching = [lp for lp in loops if sel_v[lp].any()]
    if touching:
        out, n, _ = fill_holes(mesh, only=touching)
        return out, n
    # nothing open there: open the selected area, then close what was opened
    opened = remove_dangling_faces(mesh.remove_faces(selected))
    old_ids = set()
    for lp in boundary_loops(mesh.faces) if loops else []:
        old_ids |= set(map(tuple, np.round(mesh.vertices[lp], 6)))
    def new_loops(m):
        return [lp for lp in boundary_loops(m.faces)
                if not set(map(tuple, np.round(m.vertices[lp], 6))) <= old_ids]
    cur = new_loops(opened)
    if not cur:
        return mesh, 0
    if len(cur) >= 2:
        # the outer opening (largest in its plane) and openings inside it (a channel)
        def area(m, lp):
            _, _, xy, _ = _loop_frame(m.vertices, lp)
            return abs(0.5 * np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - xy[:, 1] * np.roll(xy[:, 0], -1)))
        for _ in range(60):
            outer = max(cur, key=lambda lp: area(opened, lp))
            c, n, xy, (t, u) = _loop_frame(opened.vertices, outer)
            # normal towards the outside of the model: away from the remaining surface near the loop
            rest = opened.face_centroids()
            near = np.linalg.norm(rest - c, axis=1) < 2.0 * float(np.linalg.norm(xy, axis=1).max())
            if near.any() and ((rest[near] - c) @ n).mean() > 0:
                n = -n
            inner = []
            for lp in cur:
                if lp is outer:
                    continue
                q = opened.vertices[lp].mean(0) - c
                if _inside((q @ t, q @ u), xy):
                    inner.append(lp)
            shallow = [lp for lp in inner if ((opened.vertices[lp] - c) @ n).max() > -clearance]
            if not shallow:
                break
            ring = np.zeros(opened.n_vertices, bool)
            for lp in shallow:
                ring[lp] = True
            opened = remove_dangling_faces(opened.remove_faces(ring[opened.faces].any(1)))
            cur = new_loops(opened)
            if len(cur) < 2:
                break
    out, n, _ = fill_holes(opened, only=cur)
    return out, n


# ---------------------------------------------------------------------- screw channels
class Channel:
    """A screw channel (round tunnel or blind hole) found in a model."""

    def __init__(self, axis, centre, radius, h0, h1, wall):
        self.axis = axis  # unit
        self.centre = centre  # point on the axis
        self.radius = radius
        self.h0, self.h1 = h0, h1  # extent along the axis (axis @ point)
        self.wall = wall  # bool per face

    def end(self, top=True):
        h = self.h1 if top else self.h0
        return self.centre + self.axis * (h - self.centre @ self.axis)


def _outward_sign(mesh: Mesh) -> float:
    from .model_builder import boundary_loops, signed_volume

    if not boundary_loops(mesh.faces):
        return 1.0 if signed_volume(mesh.vertices, mesh.faces) >= 0 else -1.0
    return 1.0


def find_channels(mesh: Mesh, r_range=(0.6, 2.4), voxel=0.5) -> list:
    """Round channels in the surface (e.g. screw access holes of implant crowns).

    Each triangle votes for the axis of the cylinder it would lie on (the point at distance r along
    its normal, into the hole); the walls of a real channel vote along one line, curved outer
    surfaces scatter. Per radius, lines of votes become channels when their wall goes (almost) all
    around (grooves and fissures do not)."""
    if mesh.n_faces == 0:
        return []
    fn = mesh.face_normals() * _outward_sign(mesh)
    cen = mesh.face_centroids()
    tri = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    offs = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    cands = []
    for r in np.arange(r_range[0], r_range[1] + 1e-9, 0.1):
        c = cen + fn * r
        keys = np.floor(c / voxel).astype(np.int64)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        w = np.bincount(inv.ravel(), weights=area)
        lo = uniq.min(0) - 1
        dims = uniq.max(0) - lo + 2

        def code(k):
            return ((k[:, 0] - lo[0]) * dims[1] + (k[:, 1] - lo[1])) * dims[2] + (k[:, 2] - lo[2])

        ucode = code(uniq)
        order = np.argsort(ucode)
        sc, sw = ucode[order], w[order]
        wn = np.zeros(len(uniq))
        for o in offs:  # votes of the voxel and its neighbours (an axis on a voxel border splits them)
            q = code(uniq + o)
            pos = np.clip(np.searchsorted(sc, q), 0, len(sc) - 1)
            hit = sc[pos] == q
            wn[hit] += sw[pos[hit]]
        need = max(1.5, 0.45 * 2 * np.pi * r * 3 * voxel)  # most of the wall ring over three voxels
        hot = uniq[wn >= need]
        if len(hot) < 3:
            continue
        # connected lines of hot voxels
        hcode = code(hot)
        horder = np.argsort(hcode)
        hs = hcode[horder]
        label = -np.ones(len(hot), int)
        nlab = 0
        for start in range(len(hot)):
            if label[start] >= 0:
                continue
            label[start] = nlab
            stack = [start]
            while stack:
                q = stack.pop()
                nb = code(hot[q] + offs)
                pos = np.clip(np.searchsorted(hs, nb), 0, len(hs) - 1)
                for p_ in horder[pos[hs[pos] == nb]]:
                    if label[p_] < 0:
                        label[p_] = nlab
                        stack.append(p_)
            nlab += 1
        for g in range(nlab):
            pts = (hot[label == g] + 0.5) * voxel
            if len(pts) < 3:
                continue
            c0 = pts.mean(0)
            _, sv, vt = np.linalg.svd(pts - c0, full_matrices=False)
            axis = vt[0]
            rel = cen - c0
            h = rel @ axis
            lat = rel - np.outer(h, axis)
            dist = np.linalg.norm(lat, axis=1)
            toward = -np.einsum("ij,ij->i", lat / (dist[:, None] + 1e-12), fn)
            span = float(np.ptp(pts @ axis)) / 2 + 3.0
            wall = (np.abs(dist - r) < 0.35) & (np.abs(fn @ axis) < 0.35) & (toward > 0.6) & (np.abs(h) < span)
            if area[wall].sum() < 2.0:
                continue
            t = np.cross(axis, [1.0, 0, 0] if abs(axis[0]) < 0.9 else [0, 1.0, 0])
            t /= np.linalg.norm(t)
            u = np.cross(axis, t)
            ang = np.arctan2(lat[wall] @ u, lat[wall] @ t)
            if len(np.unique(((ang + np.pi) / (2 * np.pi) * 12).astype(int) % 12)) < 10:
                continue
            hw = cen[wall] @ axis
            if hw.max() - hw.min() < 1.0:
                continue
            cands.append((float(area[wall].sum()), Channel(axis, c0, float(np.median(dist[wall])),
                                                           float(hw.min()), float(hw.max()), wall)))
    # one channel per axis: keep the candidate with the most wall
    cands.sort(key=lambda x: -x[0])
    out = []
    for _, ch in cands:
        if any(abs(o.axis @ ch.axis) > 0.95 and
               np.linalg.norm((ch.centre - o.centre) - ((ch.centre - o.centre) @ o.axis) * o.axis) < 0.8
               for o in out):
            continue
        out.append(ch)
    return out


def close_channel(mesh: Mesh, ch: "Channel", towards, rim: float = 0.8, clearance: float = 1.0):
    """Close the opening of a channel on the side of the point ``towards`` (e.g. the camera):
    the rim around the opening and the top of the channel wall are replaced by a smooth patch that
    continues the surface around it; the channel is capped deeper inside. Returns (mesh, ok)."""
    axis = ch.axis.copy()
    top = (np.asarray(towards, float) - ch.centre) @ axis > 0
    if not top:
        axis = -axis
    end = ch.end(top)
    cen = mesh.face_centroids()
    rel = cen - end
    h = rel @ axis
    dist = np.linalg.norm(rel - np.outer(h, axis), axis=1)
    fn = mesh.face_normals()
    own_wall = ch.wall if len(ch.wall) == mesh.n_faces else np.zeros(mesh.n_faces, bool)
    # the rim: surface lying across the opening (not the side wall of a wider hole next to it)
    sel = (dist < ch.radius + rim) & (h > -0.6) & (h < 2.5) & (np.linalg.norm(rel, axis=1) < ch.radius + rim + 3) & \
        ((np.abs(fn @ axis) > 0.5) | (own_wall & (h > -0.6)))
    other_open = channel_openings(mesh, ch)[1 if top else 0]
    if not other_open:
        # blind channel: closing its only opening would seal a hollow inside; fill it all instead
        length = ch.h1 - ch.h0
        inside = (dist < ch.radius + 0.3) & (h <= 0.0) & (h >= -length - 0.6)
        sel |= inside | own_wall
    if not sel.any():
        return mesh, False
    out, n = fill_in_selection(mesh, sel, clearance)
    return out, n > 0


def channel_openings(mesh: Mesh, ch: "Channel") -> tuple[bool, bool]:
    """(top open, bottom open): an end is closed when surface lies across it just outside."""
    cen = mesh.face_centroids()
    res = []
    for top in (True, False):
        d = ch.axis if top else -ch.axis
        rel = cen - ch.end(top)
        h = rel @ d
        lat = np.linalg.norm(rel - np.outer(rel @ ch.axis, ch.axis), axis=1)
        covered = ((lat < 0.7 * ch.radius) & (h > 0.05) & (h < 2.5)).any()
        res.append(not covered)
    return res[0], res[1]


def channel_at(mesh: Mesh, point) -> "Channel | None":
    """The round hole whose wall was clicked: radius and axis at the click, then the wall followed
    up and down along the axis as far as it keeps that radius (its upper and lower boundary). In a
    stepped hole (e.g. a ti-base seat with the screw channel above it) only the clicked part."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .implant_fit import search_cylinder

    point = np.asarray(point, float)
    fn = mesh.face_normals() * _outward_sign(mesh)
    cen = mesh.face_centroids()
    tri = mesh.vertices[mesh.faces]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    near = np.flatnonzero(np.linalg.norm(cen - point, axis=1) < 15.0)
    found = search_cylinder(cen[near], fn[near], area[near], point, r_range=(0.5, 3.6), concave=True)
    if found is None:
        return None
    axis, c0, r = found[0], found[1], found[2]
    rel = cen - c0
    h = rel @ axis
    lat = rel - np.outer(h, axis)
    dist = np.linalg.norm(lat, axis=1)
    toward = -np.einsum("ij,ij->i", lat / (dist[:, None] + 1e-12), fn)
    wall = (np.abs(dist - r) < 0.25) & (np.abs(fn @ axis) < 0.4) & (toward > 0.5) & \
        (np.linalg.norm(cen - point, axis=1) < 15.0)
    if wall.sum() < 10:
        return None  # not a hole (the surface there is not concave around an axis)
    # the connected wall around the click
    ids = np.flatnonzero(wall)
    f = mesh.faces[ids]
    rows = np.repeat(np.arange(len(ids)), 3)
    m = coo_matrix((np.ones(len(rows)), (rows, f.ravel())), shape=(len(ids), mesh.n_vertices)).tocsr()
    adj = m @ m.T
    _, lab = connected_components(adj, directed=False)
    seed = int(np.argmin(np.linalg.norm(cen[ids] - point, axis=1)))
    keep = ids[lab == lab[seed]]
    wall = np.zeros(mesh.n_faces, bool)
    wall[keep] = True
    hw = cen[wall] @ axis
    return Channel(axis, c0, float(np.median(dist[wall])), float(hw.min()), float(hw.max()), wall)
