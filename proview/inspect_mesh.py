"""Mesh inspection (like an inspector in mesh tools): holes, open edges, non-manifold spots,
loose pieces, degenerate and flipped triangles - and one-click repair."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from .heal import folded_faces, heal_all, intersecting_faces
from .mesh import Mesh

PLURAL = {"layers": "unjoined layers", "edge": "open edges", "hole": "holes", "nonmanifold": "non-manifold spots", "loose": "loose pieces",
          "degenerate": "degenerate spots", "flipped": "flipped spots",
          "folded": "folded spots", "intersect": "crossing spots"}
SINGULAR = {"layers": "unjoined layers", "edge": "open edge", "hole": "hole", "nonmanifold": "non-manifold spot", "loose": "loose piece",
            "degenerate": "degenerate spot", "flipped": "flipped spot",
            "folded": "folded spot", "intersect": "crossing spot"}

KINDS = {
    "layers": ("Layers not joined", (0.35, 1.0, 0.35)),
    "edge": ("Open edge", (0.15, 0.35, 1.0)),
    "hole": ("Hole", (1.0, 0.15, 0.12)),
    "nonmanifold": ("Non-manifold", (1.0, 0.2, 1.0)),
    "loose": ("Loose piece", (1.0, 0.85, 0.1)),
    "degenerate": ("Degenerate triangles", (1.0, 0.55, 0.1)),
    "flipped": ("Flipped triangles", (0.2, 0.9, 0.95)),
    "folded": ("Folded triangles", (1.0, 0.4, 0.65)),
    "intersect": ("Crossing triangles", (0.7, 0.45, 1.0)),
}


@dataclass
class Issue:
    kind: str
    position: np.ndarray
    normal: np.ndarray
    size: float = 0.0  # mm (hole / piece size) or a count
    loop: list | None = None  # boundary vertices of a hole / edge
    faces: np.ndarray | None = None  # faces involved (loose pieces, degenerate, flipped)

    @property
    def label(self) -> str:
        name = KINDS[self.kind][0]
        if self.kind in ("edge", "hole", "layers"):
            return f"{name}: {self.size:.1f} mm"
        if self.kind == "loose":
            return f"{name}: {int(self.size)} triangles"
        if self.kind in ("degenerate", "flipped", "folded", "intersect"):
            return f"{name}: {int(self.size)}"
        return name


@dataclass
class Report:
    issues: list = field(default_factory=list)
    n_faces: int = 0
    n_parts: int = 1
    closed: bool = False

    def count(self, kind):
        return sum(1 for i in self.issues if i.kind == kind)

    @property
    def summary(self) -> str:
        parts = []
        for k in ("layers", "hole", "edge", "nonmanifold", "folded", "intersect", "loose", "degenerate", "flipped"):
            n = self.count(k)
            if n:
                parts.append(f"{n} {PLURAL[k] if n > 1 else SINGULAR[k]}")
        state = "closed (watertight)" if self.closed and not parts else ("open" if self.count("edge") else "")
        head = f"{self.n_faces:,} triangles, {self.n_parts} part(s)" + (f", {state}" if state else "")
        return head + (": " + ", ".join(parts) if parts else ": no problems found")


def _clusters(points: np.ndarray, radius: float) -> list[np.ndarray]:
    """Groups of points closer than ``radius`` (indices)."""
    if len(points) == 0:
        return []
    from scipy.sparse.csgraph import connected_components

    tree = cKDTree(points)
    pairs = tree.query_pairs(radius, output_type="ndarray")
    from scipy.sparse import coo_matrix

    n = len(points)
    g = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)) if len(pairs) else \
        coo_matrix((n, n))
    _, lab = connected_components(g, directed=False)
    return [np.flatnonzero(lab == k) for k in range(lab.max() + 1)]


def _outer_loop(v, loops, diag):
    """The open edge of an open model (a scan's edge): the longest loop, if it is large."""
    from .model_builder import _loop_length
    from .repair import loop_size

    if not loops:
        return None
    lp = max(loops, key=lambda x: _loop_length(v, x))
    return lp if loop_size(v, lp) >= 0.25 * diag else None


def _loop_parts(mesh, loops):
    """The part (connected piece) each loop belongs to, and the face labels."""
    count, lab = mesh.connected_components()
    vpart = np.full(len(mesh.vertices), -1)
    vpart[mesh.faces.ravel()] = np.repeat(lab, 3)
    return [int(vpart[lp[0]]) for lp in loops], lab


def _edges_and_layers(mesh, loops, gap=1.5):
    """Outer edges (the longest large loop of each part) and pairs of such edges of different
    parts lying within ``gap`` of each other along their whole length (layers to be joined)."""
    from .model_builder import _loop_length
    from .repair import loop_size

    v = mesh.vertices
    part_of, lab = _loop_parts(mesh, loops)
    edges = set()
    for p in set(part_of):
        mine = [i for i, q in enumerate(part_of) if q == p]
        fv = v[np.unique(mesh.faces[lab == p])]
        pdiag = float(np.linalg.norm(fv.max(0) - fv.min(0))) or 1.0
        best = max(mine, key=lambda i: _loop_length(v, loops[i]))
        if loop_size(v, loops[best]) >= 0.25 * pdiag:
            edges.add(best)
    pairs, used = [], set()
    cand = sorted(edges, key=lambda i: -_loop_length(v, loops[i]))
    for a in cand:
        if a in used:
            continue
        ta = cKDTree(v[loops[a]])
        for b in cand:
            if b == a or b in used or part_of[b] == part_of[a]:
                continue
            d1 = ta.query(v[loops[b]])[0]
            d2 = cKDTree(v[loops[b]]).query(v[loops[a]])[0]
            if np.percentile(d1, 90) < gap and np.percentile(d2, 90) < gap:
                pairs.append((a, b))
                used |= {a, b}
                break
    return edges, pairs


def analyze(mesh: Mesh, keep_outer_edge: bool = True) -> Report:
    """Find the problems of a mesh. With ``keep_outer_edge`` the longest open edge of an open
    model (a scan's edge) is an 'edge', not a 'hole'."""
    from .model_builder import _loop_length, boundary_loops
    from .repair import loop_size

    rep = Report(n_faces=mesh.n_faces)
    if mesh.n_faces == 0:
        return rep
    v, f = mesh.vertices, mesh.faces
    vn = mesh.vertex_normals()
    fn = mesh.face_normals()
    cen = mesh.face_centroids()
    diag = float(np.linalg.norm(v.max(0) - v.min(0))) or 1.0
    # edges
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    e = e.astype(np.int64)
    es = np.sort(e, 1)
    big = np.int64(len(v) + 1)
    _, inv, cnt = np.unique(es[:, 0] * big + es[:, 1], return_inverse=True, return_counts=True)
    inv = inv.ravel()
    # holes / open edges
    loops = boundary_loops(orient_consistently(mesh).faces)  # flipped triangles are no holes
    edges, pairs = _edges_and_layers(mesh, loops) if loops else (set(), [])
    in_pair = {i for pr in pairs for i in pr}
    for a, b in pairs:  # two layers (e.g. a crown's outer and inner surface) whose margins face each other
        pts = v[loops[a]]
        k = int(np.argmax(pts[:, 2]))
        n = vn[loops[a]].mean(0)
        rep.issues.append(Issue("layers", pts[k], n / (np.linalg.norm(n) or 1.0), loop_size(v, loops[a]),
                                loop=list(loops[a]) + [loops[a][0]] + list(loops[b])))
    for i, lp in enumerate(loops):
        if i in in_pair:
            continue
        pts = v[lp]
        c = pts.mean(0)
        k = int(np.argmin(np.linalg.norm(pts - c, axis=1)))
        n = vn[lp].mean(0)
        n = n / (np.linalg.norm(n) or 1.0)
        kind = "edge" if keep_outer_edge and i in edges else "hole"
        rep.issues.append(Issue(kind, pts[k], n, loop_size(v, lp), loop=list(lp)))
    # non-manifold edges (3+ triangles) and vertices where open edges cross (bowties)
    bad_e = np.flatnonzero(cnt[inv] > 2)
    nm_pts = list(v[es[bad_e]].mean(1)) if len(bad_e) else []
    open_e = es[cnt[inv] == 1]
    if len(open_e):
        nb = np.bincount(open_e.ravel(), minlength=len(v))
        nm_pts += list(v[nb > 2])
    if nm_pts:
        nm_pts = np.array(nm_pts)
        for grp in _clusters(nm_pts, 1.0):
            p = nm_pts[grp].mean(0)
            k = int(np.argmin(np.linalg.norm(v - p, axis=1)))
            rep.issues.append(Issue("nonmanifold", v[k], vn[k], len(grp)))
    # flipped: an edge walked the same way by two triangles
    _, dcnt = np.unique(e[:, 0] * big + e[:, 1], return_counts=True)
    if (dcnt > 1).any():
        de, dinv, dc = np.unique(e, axis=0, return_inverse=True, return_counts=True)
        dinv = dinv.ravel()
        bad = (dc[dinv] > 1).reshape(3, -1).any(0)
        flip_faces = np.flatnonzero(bad)
        for grp in _clusters(cen[flip_faces], 1.5):
            ids = flip_faces[grp]
            p = cen[ids].mean(0)
            rep.issues.append(Issue("flipped", p, fn[ids].mean(0) / (np.linalg.norm(fn[ids].mean(0)) or 1), len(ids),
                                    faces=ids))
    # degenerate triangles
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    degen = np.flatnonzero((area < 1e-8) | (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 2] == f[:, 0]))
    for grp in _clusters(cen[degen], 1.5):
        ids = degen[grp]
        rep.issues.append(Issue("degenerate", cen[ids].mean(0), np.array([0, 0, 1.0]), len(ids), faces=ids))
    # folded over / passing through each other
    folds = folded_faces(mesh)
    cross = np.setdiff1d(intersecting_faces(mesh), folds)
    for kind, bad in (("folded", folds), ("intersect", cross)):
        for grp in _clusters(cen[bad], 1.0):
            ids = bad[grp]
            k = int(np.argmin(np.linalg.norm(cen[ids] - cen[ids].mean(0), axis=1)))
            n = vn[f[ids]].sum((0, 1))
            rep.issues.append(Issue(kind, cen[ids[k]], n / (np.linalg.norm(n) or 1.0), len(ids), faces=ids))
    # parts
    count, lab = mesh.connected_components()
    rep.n_parts = 1
    if count > 1:
        sizes = np.bincount(lab, minlength=count)
        rep.n_parts = int((sizes > 0).sum())  # points without triangles are no parts
        for k in np.flatnonzero((sizes > 0) & (sizes < max(0.02 * sizes.max(), 1))):
            ids = np.flatnonzero(lab == k)
            p = cen[ids].mean(0)
            n = fn[ids].mean(0)
            rep.issues.append(Issue("loose", p, n / (np.linalg.norm(n) or 1.0), len(ids), faces=ids))
    rep.closed = not loops and not len(bad_e)
    rep.diag = diag
    return rep


def repair_all(mesh: Mesh, keep_outer_edge: bool = True, max_hole: float = 1e9, progress=lambda t: None):
    """Fix what analyze() finds: degenerate / repeated triangles, flipped triangles, non-manifold
    spots, holes (except the outer edge of an open model when ``keep_outer_edge``), loose pieces."""
    from .fuse import _repair_seam
    from .model_builder import _loop_length, boundary_loops
    from .repair import fill_holes, remove_dangling_faces

    progress("Removing degenerate and repeated triangles")
    v, f = mesh.vertices, mesh.faces
    tri = v[f]
    area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
    keep = (area > 1e-8) & (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 2] != f[:, 0])
    _, first = np.unique(np.sort(f, 1), axis=0, return_index=True)
    dup = np.ones(len(f), bool)
    dup[first] = False
    mesh = mesh.keep_faces(keep & ~dup)
    progress("Making the triangles face the same way")
    mesh = orient_consistently(mesh)
    progress("Removing loose pieces")
    count, lab = mesh.connected_components()
    if count > 1:
        sizes = np.bincount(lab, minlength=count)
        mesh = mesh.keep_faces(sizes[lab] >= 0.02 * sizes.max())
    progress("Fixing non-manifold spots")
    rep = analyze(mesh, keep_outer_edge)
    spots = [i.position for i in rep.issues if i.kind == "nonmanifold"]
    if spots:
        outer = [i.loop for i in rep.issues if i.kind in ("edge", "layers")]
        keep_pts = mesh.vertices[np.concatenate(outer)] if outer else None
        mesh = _repair_seam(mesh, np.array(spots), radius=2.0, max_hole=6.0, keep_pts=keep_pts)
    mesh = remove_dangling_faces(mesh)
    loops = boundary_loops(mesh.faces)
    if loops and _edges_and_layers(mesh, loops)[1]:
        from .fuse import join_layers

        progress("Joining the layers")
        mesh, _ = join_layers(mesh, 1.5, progress=progress)
    progress("Filling holes")
    loops = boundary_loops(mesh.faces)
    if loops:
        edges = _edges_and_layers(mesh, loops)[0] if keep_outer_edge else set()
        fill = [lp for i, lp in enumerate(loops) if i not in edges]
        if fill:
            mesh, _, _ = fill_holes(mesh, max_size=max_hole, only=fill)
    progress("Looking for folded and crossing triangles")
    return heal_all(mesh, progress=progress)


def orient_consistently(mesh: Mesh) -> Mesh:
    """Turn triangles so that neighbours agree (each piece follows its largest consistent patch)."""
    from collections import deque

    f = mesh.faces.copy()
    m = len(f)
    if m == 0:
        return mesh
    e = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    fid = np.tile(np.arange(m), 3)
    key = np.sort(e, 1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    ks = key[order]
    same = np.all(ks[1:] == ks[:-1], axis=1)
    a, b = order[:-1][same], order[1:][same]
    # neighbour pairs: (face, face, same direction?) - only manifold pairs
    fa, fb = fid[a], fid[b]
    agree = ~np.all(e[a] == e[b], axis=1)  # opposite direction = consistent
    if agree.all():
        return mesh
    nbrs = [[] for _ in range(m)]
    for x, y, ok in zip(fa.tolist(), fb.tolist(), agree.tolist()):
        nbrs[x].append((y, ok))
        nbrs[y].append((x, ok))
    flip = np.zeros(m, bool)
    seen = np.zeros(m, bool)
    for start in range(m):
        if seen[start]:
            continue
        seen[start] = True
        q = deque([start])
        comp = [start]
        while q:
            x = q.popleft()
            for y, ok in nbrs[x]:
                if not seen[y]:
                    seen[y] = True
                    flip[y] = flip[x] if ok else not flip[x]
                    q.append(y)
                    comp.append(y)
        comp = np.array(comp)
        if flip[comp].sum() > len(comp) / 2:  # keep the majority's direction
            flip[comp] = ~flip[comp]
    f[flip] = f[flip][:, ::-1]
    return Mesh(mesh.vertices, f, mesh.colors)
