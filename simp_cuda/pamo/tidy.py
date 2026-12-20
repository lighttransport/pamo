from collections import defaultdict

import numpy as np


def _tri_stats(verts, i, j, k):
    p0 = verts[i]
    p1 = verts[j]
    p2 = verts[k]
    n = np.cross(p1 - p0, p2 - p0)
    e01 = p1 - p0
    e02 = p2 - p0
    e12 = p2 - p1
    l01 = np.linalg.norm(e01)
    l02 = np.linalg.norm(e02)
    l12 = np.linalg.norm(e12)
    if min(l01, l02, l12) <= 0.0:
        return n, 0.0
    c0 = np.dot(e01, e02) / (l01 * l02)
    c1 = np.dot(-e01, e12) / (l01 * l12)
    c2 = np.dot(-e02, -e12) / (l02 * l12)
    angles = np.degrees(np.arccos(np.clip([c0, c1, c2], -1.0, 1.0)))
    return n, float(angles.min())


def _normal_angle(n1, n2):
    a = np.linalg.norm(n1)
    b = np.linalg.norm(n2)
    if a <= 0.0 or b <= 0.0:
        return None
    cos = np.clip(np.dot(n1, n2) / (a * b), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def _orient(a, b, c, d):
    return float(np.dot(b - a, np.cross(c - a, d - a)))


def _seg_tri(p, q, a, b, c):
    sp = _orient(a, b, c, p)
    sq = _orient(a, b, c, q)
    if (sp > 0.0 and sq > 0.0) or (sp < 0.0 and sq < 0.0):
        return False
    if sp == 0.0 and sq == 0.0:
        return False
    s1 = _orient(p, q, a, b)
    s2 = _orient(p, q, b, c)
    s3 = _orient(p, q, c, a)
    return (s1 >= 0.0 and s2 >= 0.0 and s3 >= 0.0) or (s1 <= 0.0 and s2 <= 0.0 and s3 <= 0.0)


def _cross2(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _seg2_cross(a, b, c, d):
    d1 = _cross2(c, d, a)
    d2 = _cross2(c, d, b)
    d3 = _cross2(a, b, c)
    d4 = _cross2(a, b, d)
    return ((d1 > 0.0) != (d2 > 0.0)) and ((d3 > 0.0) != (d4 > 0.0)) and d1 != 0.0 and d2 != 0.0 and d3 != 0.0 and d4 != 0.0


def _point_in_tri2(p, a, b, c):
    s1 = _cross2(a, b, p)
    s2 = _cross2(b, c, p)
    s3 = _cross2(c, a, p)
    return (s1 > 0.0 and s2 > 0.0 and s3 > 0.0) or (s1 < 0.0 and s2 < 0.0 and s3 < 0.0)


def _coplanar_overlap(t, u, shared):
    n = np.cross(t[1] - t[0], t[2] - t[0])
    axis = int(np.argmax(np.abs(n)))

    def proj(p):
        if axis == 0:
            return np.array([p[1], p[2]])
        if axis == 1:
            return np.array([p[2], p[0]])
        return np.array([p[0], p[1]])

    a = [proj(p) for p in t]
    b = [proj(p) for p in u]
    for i in range(3):
        for j in range(3):
            if _seg2_cross(a[i], a[(i + 1) % 3], b[j], b[(j + 1) % 3]):
                return True
    if not shared:
        if _point_in_tri2(a[0], b[0], b[1], b[2]) or _point_in_tri2(b[0], a[0], a[1], a[2]):
            return True
    return False


def _tri_tri(t, u, shared):
    du = [_orient(t[0], t[1], t[2], u[i]) for i in range(3)]
    dt = [_orient(u[0], u[1], u[2], t[i]) for i in range(3)]
    if du[0] == 0.0 and du[1] == 0.0 and du[2] == 0.0:
        return _coplanar_overlap(t, u, shared)
    if shared == 1:
        if _seg_tri(t[1], t[2], u[0], u[1], u[2]):
            return True
        if _seg_tri(u[1], u[2], t[0], t[1], t[2]):
            return True
        return False
    if (du[0] > 0.0 and du[1] > 0.0 and du[2] > 0.0) or (du[0] < 0.0 and du[1] < 0.0 and du[2] < 0.0):
        return False
    if (dt[0] > 0.0 and dt[1] > 0.0 and dt[2] > 0.0) or (dt[0] < 0.0 and dt[1] < 0.0 and dt[2] < 0.0):
        return False
    for i in range(3):
        if _seg_tri(t[i], t[(i + 1) % 3], u[0], u[1], u[2]):
            return True
        if _seg_tri(u[i], u[(i + 1) % 3], t[0], t[1], t[2]):
            return True
    return False


def _intersects_any(verts, faces, bmin, bmax, tri_ids, tri_pts, own0, own1):
    lo = tri_pts.min(axis=0)
    hi = tri_pts.max(axis=0)
    cand = np.where(np.all(bmin <= hi, axis=1) & np.all(bmax >= lo, axis=1))[0]
    masks = {}
    for j in cand:
        j = int(j)
        if j == own0 or j == own1:
            continue
        ids = (int(faces[j, 0]), int(faces[j, 1]), int(faces[j, 2]))
        shared_ids = [v for v in tri_ids if v in ids]
        shared = len(shared_ids)
        if shared >= 2:
            continue
        t = tri_pts
        u = verts[list(ids)]
        if shared == 1:
            sv = shared_ids[0]
            ti = tri_ids.index(sv)
            ui = ids.index(sv)
            t = np.array([tri_pts[(ti + k) % 3] for k in range(3)])
            u = np.array([verts[ids[(ui + k) % 3]] for k in range(3)])
        if _tri_tri(t, u, shared):
            return True
    return False



def _build_grid(lo, hi):
    mins = lo.min(axis=0)
    extent = float((hi.max(axis=0) - mins).max())
    cell = max(0.02, extent / 64.0)

    def keys(lo_, hi_):
        a = np.floor((lo_ - mins) / cell).astype(int)
        b = np.floor((hi_ - mins) / cell).astype(int)
        for x in range(a[0], b[0] + 1):
            for y in range(a[1], b[1] + 1):
                for z in range(a[2], b[2] + 1):
                    yield (x, y, z)

    grid = defaultdict(list)
    for i in range(len(lo)):
        for k in keys(lo[i], hi[i]):
            grid[k].append(i)
    return grid, keys


def _intersects_any_grid(verts, faces, tri_pts, lo, hi, grid, keys, tri_ids, own0, own1):
    lo_ = tri_pts.min(axis=0)
    hi_ = tri_pts.max(axis=0)
    cand = set()
    for k in keys(lo_, hi_):
        cand.update(grid.get(k, ()))
    if not cand:
        return False
    cand = np.array(sorted(cand), dtype=int)
    cand = cand[np.all(lo[cand] <= hi_, axis=1) & np.all(hi[cand] >= lo_, axis=1)]
    for j in cand:
        j = int(j)
        if j == own0 or j == own1:
            continue
        ids = [int(x) for x in faces[j]]
        shared_ids = [x for x in tri_ids if x in ids]
        shared = len(shared_ids)
        if shared >= 2:
            continue
        t = tri_pts
        u = verts[ids]
        if shared == 1:
            sv = shared_ids[0]
            ti = tri_ids.index(sv)
            ui = ids.index(sv)
            t = np.array([tri_pts[(ti + k) % 3] for k in range(3)])
            u = np.array([verts[ids[(ui + k) % 3]] for k in range(3)])
        if _tri_tri(t, u, shared):
            return True
    return False


def _find_intersections(verts, faces):
    tri_pts = verts[faces]
    lo = tri_pts.min(axis=1)
    hi = tri_pts.max(axis=1)
    grid, keys = _build_grid(lo, hi)
    pairs = []
    for i in range(len(faces)):
        cand = set()
        for k in keys(lo[i], hi[i]):
            cand.update(grid.get(k, ()))
        idsi = set(int(x) for x in faces[i])
        t = tri_pts[i]
        for j in cand:
            if j <= i:
                continue
            idsj = set(int(x) for x in faces[j])
            shared = len(idsi & idsj)
            if shared >= 2:
                continue
            if not (np.all(lo[i] <= hi[j]) and np.all(hi[i] >= lo[j])):
                continue
            u = tri_pts[j]
            if shared == 1:
                sv = list(idsi & idsj)[0]
                li = [int(x) for x in faces[i]]
                lj = [int(x) for x in faces[j]]
                ti = li.index(sv)
                ui = lj.index(sv)
                t2 = tri_pts[i][[(ti + k) % 3 for k in range(3)]]
                u2 = tri_pts[j][[(ui + k) % 3 for k in range(3)]]
            else:
                t2 = t
                u2 = u
            if _tri_tri(t2, u2, shared):
                pairs.append((i, int(j), shared))
    return pairs


def _repair_intersections(verts, faces, max_flips=16):
    """Flip edges around existing intersecting pairs to remove them."""
    faces = np.array(faces, copy=True)
    for _ in range(max_flips):
        pairs = _find_intersections(verts, faces)
        if not pairs:
            return faces, True
        bad_faces = sorted(set([p[0] for p in pairs] + [p[1] for p in pairs]))
        edges = set()
        for fi in bad_faces:
            ids = [int(x) for x in faces[fi]]
            for k in range(3):
                a, b = ids[k], ids[(k + 1) % 3]
                edges.add((a, b) if a < b else (b, a))
        inc = defaultdict(list)
        for fi, tri in enumerate(faces):
            ids = [int(x) for x in tri]
            for k in range(3):
                a, b = ids[k], ids[(k + 1) % 3]
                inc[(a, b) if a < b else (b, a)].append(fi)
        accepted = False
        for edge in sorted(edges):
            fs = inc.get(edge, [])
            if len(fs) != 2:
                continue
            f0, f1 = fs
            u, w = edge
            ids0 = [int(x) for x in faces[f0]]
            ids1 = [int(x) for x in faces[f1]]
            if (ids0.index(u) + 1) % 3 == ids0.index(w):
                a, b = u, w
            elif (ids0.index(w) + 1) % 3 == ids0.index(u):
                a, b = w, u
            else:
                continue
            if (ids1.index(b) + 1) % 3 != ids1.index(a):
                continue
            c = [x for x in ids0 if x != a and x != b][0]
            d = [x for x in ids1 if x != a and x != b][0]
            if c == d:
                continue
            key = (c, d) if c < d else (d, c)
            if any(fi != f0 and fi != f1 for fi in inc.get(key, ())):
                continue
            n_new1 = np.cross(verts[d] - verts[a], verts[c] - verts[a])
            n_new2 = np.cross(verts[b] - verts[d], verts[c] - verts[d])
            if np.linalg.norm(n_new1) <= 1e-12 or np.linalg.norm(n_new2) <= 1e-12:
                continue
            oldn1 = np.cross(verts[ids0[1]] - verts[ids0[0]], verts[ids0[2]] - verts[ids0[0]])
            oldn2 = np.cross(verts[ids1[1]] - verts[ids1[0]], verts[ids1[2]] - verts[ids1[0]])
            if np.dot(n_new1, oldn1) <= 0.0 or np.dot(n_new2, oldn2) <= 0.0:
                continue
            cand_faces = faces.copy()
            cand_faces[f0] = (a, d, c)
            cand_faces[f1] = (d, b, c)
            tri_pts = verts[cand_faces]
            lo = tri_pts.min(axis=1)
            hi = tri_pts.max(axis=1)
            grid, keys = _build_grid(lo, hi)
            if _intersects_any_grid(verts, cand_faces, verts[[a, d, c]], lo, hi, grid, keys,
                                    [a, d, c], f0, f1):
                continue
            if _intersects_any_grid(verts, cand_faces, verts[[d, b, c]], lo, hi, grid, keys,
                                    [d, b, c], f0, f1):
                continue
            faces = cand_faces
            accepted = True
            break
        if not accepted:
            break
    return faces, False

def drop_small_components(verts, faces, min_fraction=0.01):
    """Drop disconnected components below min_fraction of the largest one."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    verts = np.asarray(verts)
    faces = np.asarray(faces)
    if len(faces) == 0:
        return verts, faces
    rows = np.concatenate([faces[:, 0], faces[:, 1], faces[:, 2]])
    cols = np.concatenate([faces[:, 1], faces[:, 2], faces[:, 0]])
    graph = coo_matrix(
        (np.ones(len(rows), dtype=np.int8), (rows, cols)),
        shape=(len(verts), len(verts)),
    )
    ncomp, labels = connected_components(graph, directed=False)
    flabels = labels[faces[:, 0]]
    counts = np.bincount(flabels, minlength=ncomp)
    keep = np.where(counts >= min_fraction * counts.max())[0]
    mask = np.isin(flabels, keep)
    if mask.all():
        return verts, faces
    faces = faces[mask]
    used, inverse = np.unique(faces, return_inverse=True)
    return verts[used], inverse.reshape(faces.shape).astype(np.int32)


def tidy_mesh(verts, faces, max_passes=8):
    """Flip edges to improve triangle quality without creating intersections.

    Only face indices change. Each pass accepts vertex-disjoint flips that
    preserve orientation and creases (old dihedral <= 30 deg) and whose new
    triangles do not intersect any other face."""
    verts = np.asarray(verts)
    faces = np.array(faces, copy=True)

    for _ in range(max_passes):
        edge_map = {}
        edge_set = set()
        for fi in range(len(faces)):
            i, j, k = int(faces[fi, 0]), int(faces[fi, 1]), int(faces[fi, 2])
            if i < 0 or j < 0 or k < 0:
                continue
            for a, b, c in ((i, j, k), (j, k, i), (k, i, j)):
                key = (a, b) if a < b else (b, a)
                edge_map.setdefault(key, []).append((fi, c, (a, b)))
                edge_set.add(key)

        tri_pts = verts[faces]
        bmin = tri_pts.min(axis=1)
        bmax = tri_pts.max(axis=1)
        busy = set()
        flipped_any = False
        for key in sorted(edge_map):
            entries = edge_map[key]
            if len(entries) != 2:
                continue
            u, v = key
            e0, e1 = entries
            if e0[2] == (u, v) and e1[2] == (v, u):
                first, second = e0, e1
            elif e0[2] == (v, u) and e1[2] == (u, v):
                first, second = e1, e0
            else:
                continue

            a, b = first[2]
            c = first[1]
            d = second[1]
            if len({a, b, c, d}) < 4:
                continue
            if a in busy or b in busy or c in busy or d in busy:
                continue
            nd = (c, d) if c < d else (d, c)
            if nd in edge_set:
                continue

            f0, f1 = first[0], second[0]
            n_old1, min_old1 = _tri_stats(verts, a, b, c)
            n_old2, min_old2 = _tri_stats(verts, b, a, d)
            old_dihedral = _normal_angle(n_old1, n_old2)
            if old_dihedral is None or old_dihedral > 30.0:
                continue
            old_min = min(min_old1, min_old2)
            l_old1 = np.linalg.norm(n_old1)
            l_old2 = np.linalg.norm(n_old2)
            if l_old1 <= 0.0 or l_old2 <= 0.0:
                continue

            n_new1, min_new1 = _tri_stats(verts, a, d, c)
            n_new2, min_new2 = _tri_stats(verts, d, b, c)
            l_new1 = np.linalg.norm(n_new1)
            l_new2 = np.linalg.norm(n_new2)
            if l_new1 <= 0.0 or l_new2 <= 0.0:
                continue
            new_dihedral = _normal_angle(n_new1, n_new2)
            if new_dihedral is None:
                continue
            avg = (n_old1 / l_old1) + (n_old2 / l_old2)
            avg_len = np.linalg.norm(avg)
            if avg_len <= 0.0:
                continue
            avg = avg / avg_len
            u_new1 = n_new1 / l_new1
            u_new2 = n_new2 / l_new2
            if np.dot(u_new1, avg) <= 0.5 or np.dot(u_new2, avg) <= 0.5:
                continue
            u_old1 = n_old1 / l_old1
            u_old2 = n_old2 / l_old2
            if np.dot(u_new1, u_new2) < np.dot(u_old1, u_old2) - 1e-6:
                continue

            # Reject flips that would fold the quad onto itself or introduce
            # an intersection with nearby geometry (e.g. an opposite wall).
            n_ref = u_old1
            side_a = np.dot(np.cross(verts[d] - verts[c], verts[a] - verts[c]), n_ref)
            side_b = np.dot(np.cross(verts[d] - verts[c], verts[b] - verts[c]), n_ref)
            if side_a * side_b >= 0.0:
                continue

            new_min = min(min_new1, min_new2)
            accept = new_min > old_min + 1e-6
            if (not accept and 2.0 <= old_dihedral <= 30.0
                    and new_dihedral <= old_dihedral - 1.0
                    and new_min >= min(old_min, 10.0)):
                accept = True
            if not accept:
                continue

            t1_ids = [a, d, c]
            t2_ids = [d, b, c]
            t1_pts = np.array([verts[a], verts[d], verts[c]])
            t2_pts = np.array([verts[d], verts[b], verts[c]])
            if _intersects_any(verts, faces, bmin, bmax, t1_ids, t1_pts, f0, f1):
                continue
            if _intersects_any(verts, faces, bmin, bmax, t2_ids, t2_pts, f0, f1):
                continue

            faces[f0] = (a, d, c)
            faces[f1] = (d, b, c)
            tri_pts[f0] = t1_pts
            tri_pts[f1] = t2_pts
            bmin[f0] = t1_pts.min(axis=0)
            bmax[f0] = t1_pts.max(axis=0)
            bmin[f1] = t2_pts.min(axis=0)
            bmax[f1] = t2_pts.max(axis=0)
            busy.update((a, b, c, d))
            flipped_any = True

        if not flipped_any:
            break

    faces, _ = _repair_intersections(verts, faces)
    return verts, faces
