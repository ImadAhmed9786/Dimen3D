"""Extract real outer silhouette & inner hole polygons from a drawing's front view for B-Rep extrusion."""
from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

Seg = Tuple[float, float, float, float]


def bridge_profile_gaps(
    segs: List[Seg],
    view_w: float = 0.0,
    view_h: float = 0.0,
) -> Tuple[List[Seg], Dict[str, int]]:
    """Close a segmented outline only where endpoints truly meet.

    Generic, geometry-preserving repairs on vector segments (points):
    - snap endpoints that coincide within a small tolerance (<=0.5 pt,
      scaled down for tiny views) to their cluster centroid;
    - merge collinear segments on the same line (offset <0.35 pt,
      angle <1 deg) only across a genuine dash break: a positive gap
      (>=0.4 pt, <= gap_max) between two segments each at least twice
      the gap long (dash pieces, not arc-tessellation chords). This
      turns dashed hidden/outline strokes rendered as separate items
      back into the single edge they depict. Touching/overlapping
      collinear pieces are NOT unioned: they already form a continuous
      edge, and unioning them destroys junction/endpoint evidence
      (T-junctions, level counts, dangling-edge pruning) that profile
      extraction downstream relies on — on a stepped plate it merged
      outline/step/centre-line pieces into long lines crossing the
      profile and broke a previously VERIFIED reconstruction.
      Likewise short tessellation chords are never merged into long
      straight chords cutting across circles/slots;
    - bridge a leaf-to-leaf gap only when both incident edges are
      collinear with the bridge (a straight edge with a break in it)
      and substantial relative to the gap.
    No corner is ever invented: non-collinear gaps stay open for the
    caller to report as unclosed. Returns (segs, repair_counts).
    """
    counts = {"snapped": 0, "collinear_merged": 0, "bridged": 0}
    extent = max(view_w, view_h, 1.0)
    # Floor is small: on a tiny catalog view a 0.15 pt floor exceeds
    # arc-tessellation endpoint spacing and decimates circles.
    snap_tol = min(0.5, max(0.05, 0.004 * extent))
    work: List[List[float]] = [
        [float(x1), float(y1), float(x2), float(y2)]
        for x1, y1, x2, y2 in segs
        if math.hypot(x2 - x1, y2 - y1) > 1e-6
    ]
    if not work:
        return [], counts

    # --- endpoint snapping (grid-bucketed union-find) -------------------
    # Performance (Phase 15 round 7): identical pair enumeration order
    # and identical union decisions as the original implementation;
    # only the diameter-guard evaluation is cheaper:
    #  - a cluster's internal diameter is already <= snap_tol by
    #    invariant, so only cross-cluster pairs need checking;
    #  - union bounding-box width/height > snap_tol proves diameter
    #    > snap_tol, and bbox diagonal <= snap_tol proves the
    #    converse (1e-9 relative margins keep borderline cases on
    #    the exact hypot path);
    #  - a failed union between two roots stays failed as either
    #    cluster only grows (diameter is monotone), so failed root
    #    pairs are memoised instead of recomputed for every dense
    #    tessellation point pair between the same two clusters.
    # The original recomputed max() over all member pairs for every
    # candidate pair: ~1M pairs x O(m^2) on a knurled collar sheet
    # (13.7k segments, median length 0.085 pt) took ~190 s.
    pts = [(s[0], s[1]) for s in work] + [(s[2], s[3]) for s in work]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    parent = list(range(len(pts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    members_of: Dict[int, List[int]] = {i: [i] for i in range(len(pts))}
    bx0 = list(xs)
    by0 = list(ys)
    bx1 = list(xs)
    by1 = list(ys)
    failed_unions = set()
    lim = snap_tol * 1.000000001
    cell = snap_tol
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, (x, y) in enumerate(pts):
        grid.setdefault((int(math.floor(x / cell)),
                         int(math.floor(y / cell))), []).append(i)
    for (gx, gy), idxs in grid.items():
        neigh: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neigh.extend(grid.get((gx + dx, gy + dy), []))
        for i in idxs:
            xi, yi = xs[i], ys[i]
            ri = find(i)
            for j in neigh:
                if j <= i:
                    continue
                dx = xi - xs[j]
                if dx > lim or dx < -lim:
                    continue
                dy = yi - ys[j]
                if dy > lim or dy < -lim:
                    continue
                rj = j
                while parent[rj] != rj:
                    parent[rj] = parent[parent[rj]]
                    rj = parent[rj]
                if rj == ri:
                    continue
                if math.hypot(dx, dy) > snap_tol:
                    continue
                key = (ri, rj) if ri < rj else (rj, ri)
                if key in failed_unions:
                    continue
                # Diameter guard: transitive chaining along a dense
                # arc/circle tessellation must not collapse the
                # whole loop to its centroid.
                ux0 = bx0[ri] if bx0[ri] < bx0[rj] else bx0[rj]
                uy0 = by0[ri] if by0[ri] < by0[rj] else by0[rj]
                ux1 = bx1[ri] if bx1[ri] > bx1[rj] else bx1[rj]
                uy1 = by1[ri] if by1[ri] > by1[rj] else by1[rj]
                uw, uh = ux1 - ux0, uy1 - uy0
                if uw > lim or uh > lim:
                    failed_unions.add(key)
                    continue
                if math.hypot(uw, uh) > snap_tol * 0.999999999:
                    ok = True
                    for a in members_of[ri]:
                        xa, ya = xs[a], ys[a]
                        for b in members_of[rj]:
                            ddx = xa - xs[b]
                            if ddx > lim or ddx < -lim:
                                ok = False
                                break
                            ddy = ya - ys[b]
                            if ddy > lim or ddy < -lim \
                                    or math.hypot(ddx, ddy) > snap_tol:
                                ok = False
                                break
                        if not ok:
                            break
                    if not ok:
                        failed_unions.add(key)
                        continue
                members = members_of[ri] + members_of[rj]
                parent[ri] = rj
                members_of[rj] = members
                del members_of[ri]
                bx0[rj], by0[rj], bx1[rj], by1[rj] = ux0, uy0, ux1, uy1
                ri = rj
    clusters: Dict[int, List[int]] = {}
    for i in range(len(pts)):
        clusters.setdefault(find(i), []).append(i)
    snapped_pts = list(pts)
    for members in clusters.values():
        if len(members) < 2:
            continue
        cx = sum(pts[i][0] for i in members) / len(members)
        cy = sum(pts[i][1] for i in members) / len(members)
        if any(math.hypot(pts[i][0] - cx, pts[i][1] - cy) > 1e-9
               for i in members):
            counts["snapped"] += 1
        for i in members:
            snapped_pts[i] = (cx, cy)
    n = len(work)
    work = [[snapped_pts[i][0], snapped_pts[i][1],
             snapped_pts[i + n][0], snapped_pts[i + n][1]]
            for i in range(n)]
    work = [s for s in work
            if math.hypot(s[2] - s[0], s[3] - s[1]) > 1e-6]

    # --- collinear merge (dash breaks / repeated collinear items) ------
    # Performance: the original rescanned every bucket pair after
    # each single merge.  A mergeable pair must have an endpoint
    # pair within hypot(gap_max, 0.35) (axial gap <= gap_max,
    # perpendicular offset <= 0.35), and a segment shorter than
    # 2 pt can never merge (min length >= max(2, 2*gap)).  So
    # candidates come from an endpoint grid over eligible segments
    # only; the winner is the mergeable candidate with the smallest
    # original scan-order key (bucket insertion rank, ii, position
    # of jj in ii's candidate list), which is exactly the pair the
    # original scan would have merged first.  Predicate arithmetic
    # is unchanged.
    gap_max = min(2.0, max(0.75, 0.01 * extent))
    diag_order = ((-1, -1), (-1, 1), (1, -1), (1, 1))
    while True:
        # Bucket by rounded direction + line offset, as before.
        buckets: Dict[Tuple[int, int], List[int]] = {}
        keys: List[Tuple[int, int]] = []
        lens: List[float] = []
        uxs: List[float] = []
        uys: List[float] = []
        for i, (x1, y1, x2, y2) in enumerate(work):
            ang = math.atan2(y2 - y1, x2 - x1) % math.pi
            ln = math.hypot(x2 - x1, y2 - y1)
            off = abs((x2 - x1) * y1 - (y2 - y1) * x1) / ln
            key = (int(round(ang / math.radians(1.0))),
                   int(round(off / 0.35)))
            keys.append(key)
            lens.append(ln)
            uxs.append((x2 - x1) / ln)
            uys.append((y2 - y1) / ln)
            buckets.setdefault(key, []).append(i)
        eligible = [i for i in range(len(work)) if lens[i] >= 2.0]
        if len(eligible) < 2:
            break
        bucket_rank = {k: r for r, k in enumerate(buckets)}
        bucket_size = {k: len(v) for k, v in buckets.items()}
        rank_in_bucket = [0] * len(work)
        for idxs in buckets.values():
            for r, i in enumerate(idxs):
                rank_in_bucket[i] = r
        reach = math.hypot(gap_max, 0.35) * 1.000000001
        egrid: Dict[Tuple[int, int], List[int]] = {}
        for i in eligible:
            s = work[i]
            for px, py in ((s[0], s[1]), (s[2], s[3])):
                egrid.setdefault((int(math.floor(px / reach)),
                                  int(math.floor(py / reach))),
                                 []).append(i)
        cand_pairs = set()
        for i in eligible:
            s = work[i]
            for px, py in ((s[0], s[1]), (s[2], s[3])):
                gx = int(math.floor(px / reach))
                gy = int(math.floor(py / reach))
                for dgx in (-1, 0, 1):
                    for dgy in (-1, 0, 1):
                        for j in egrid.get((gx + dgx, gy + dgy), []):
                            if j > i:
                                cand_pairs.add((i, j))
                            elif j < i:
                                cand_pairs.add((j, i))
        merged_idx: Optional[Tuple[int, int, List[float]]] = None
        best_order: Optional[Tuple[int, int, int]] = None
        for ii, jj in cand_pairs:
            ki, kj = keys[ii], keys[jj]
            dak, dok = kj[0] - ki[0], kj[1] - ki[1]
            if dak == 0 and dok == 0:
                cand_pos = rank_in_bucket[jj]
            elif dak in (-1, 1) and dok in (-1, 1):
                cand_pos = bucket_size[ki] + rank_in_bucket[jj]
                for pair in diag_order:
                    if pair == (dak, dok):
                        break
                    cand_pos += bucket_size.get(
                        (ki[0] + pair[0], ki[1] + pair[1]), 0)
            else:
                continue  # original scan never considers this pair
            order = (bucket_rank[ki], ii, cand_pos)
            if best_order is not None and order >= best_order:
                continue
            a = work[ii]
            alen = lens[ii]
            aux, auy = uxs[ii], uys[ii]
            b = work[jj]
            bdx, bdy = b[2] - b[0], b[3] - b[1]
            blen = lens[jj]
            if abs(aux * bdx / blen + auy * bdy / blen) < 0.99985:
                continue  # >1 deg apart
            # Perpendicular offset of b's endpoints from a's line.
            offs = [abs(aux * (py - a[1]) - auy * (px - a[0]))
                    for px, py in ((b[0], b[1]), (b[2], b[3]))]
            if max(offs) > 0.35:
                continue
            ta = sorted([0.0, alen])
            tb = sorted([aux * (b[0] - a[0]) + auy * (b[1] - a[1]),
                         aux * (b[2] - a[0]) + auy * (b[3] - a[1])])
            gap = max(tb[0] - ta[1], ta[0] - tb[1])
            # Genuine dash break only (see docstring): positive
            # gap, both pieces dash-length relative to it.
            if gap < 0.4 or gap > gap_max \
                    or min(alen, blen) < max(2.0, 2.0 * gap):
                continue
            lo, hi = min(ta[0], tb[0]), max(ta[1], tb[1])
            merged = [a[0] + aux * lo, a[1] + auy * lo,
                      a[0] + aux * hi, a[1] + auy * hi]
            merged_idx = (ii, jj, merged)
            best_order = order
        if merged_idx is None:
            break
        ii, jj, merged = merged_idx
        work = [s for k, s in enumerate(work) if k not in (ii, jj)]
        work.append(merged)
        counts["collinear_merged"] += 1

    # --- leaf-to-leaf collinear bridge ----------------------------------
    # Performance: candidates come from a gap_max grid instead of
    # the O(leaves^2) scan; the winner per leaf is still the
    # smallest-gap qualifying leaf after it in leaf order (ties to
    # the earliest), exactly as the original scan chose.
    for _ in range(4):
        deg: Dict[Tuple[float, float], List[int]] = {}
        for i, (x1, y1, x2, y2) in enumerate(work):
            deg.setdefault((round(x1, 3), round(y1, 3)), []).append(i)
            deg.setdefault((round(x2, 3), round(y2, 3)), []).append(i)
        leaves = [p for p, idxs in deg.items() if len(idxs) == 1]
        leaf_pos = {p: i for i, p in enumerate(leaves)}
        leaf_info = []
        for p in leaves:
            si = deg[p][0]
            s = work[si]
            other_p = (s[2], s[3]) if (round(s[0], 3), round(s[1], 3)) == p \
                else (s[0], s[1])
            d1 = (p[0] - other_p[0], p[1] - other_p[1])
            leaf_info.append((si, d1, math.hypot(*d1)))
        lcell = gap_max * 1.000000001
        lgrid: Dict[Tuple[int, int], List[Tuple[float, float]]] = {}
        for p in leaves:
            lgrid.setdefault((int(math.floor(p[0] / lcell)),
                              int(math.floor(p[1] / lcell))),
                             []).append(p)
        added = False
        used = set()
        for li, p in enumerate(leaves):
            if p in used:
                continue
            si, d1, l1 = leaf_info[li]
            if l1 == 0:
                continue
            best = None
            gx = int(math.floor(p[0] / lcell))
            gy = int(math.floor(p[1] / lcell))
            for dgx in (-1, 0, 1):
                for dgy in (-1, 0, 1):
                    for q in lgrid.get((gx + dgx, gy + dgy), []):
                        qi = leaf_pos[q]
                        if qi <= li or q in used:
                            continue
                        gap = math.hypot(q[0] - p[0], q[1] - p[1])
                        if gap < 1e-6 or gap > gap_max:
                            continue
                        sj, d2, l2 = leaf_info[qi]
                        if sj == si or l2 == 0:
                            continue
                        # Incident edges must be substantial vs the
                        # gap: tessellation-chord leaves are not a
                        # broken edge.
                        if min(l1, l2) < max(1.5, 1.5 * gap):
                            continue
                        bridge = (q[0] - p[0], q[1] - p[1])
                        # Both incident edges must point along the
                        # bridge line.
                        c1 = (d1[0] * bridge[0]
                              + d1[1] * bridge[1]) / (l1 * gap)
                        c2 = -(d2[0] * bridge[0]
                               + d2[1] * bridge[1]) / (l2 * gap)
                        if c1 > 0.999 and c2 > 0.999:
                            if best is None or gap < best[0] \
                                    or (gap == best[0]
                                        and qi < best[1]):
                                best = (gap, qi, q)
            if best is not None:
                q = best[2]
                work.append([p[0], p[1], q[0], q[1]])
                used.add(p)
                used.add(q)
                counts["bridged"] += 1
                added = True
        if not added:
            break

    # --- perpendicular corner closure (Phase 46) ----------------------
    # A profile corner whose two edge stubs stop short (stroke break
    # at the corner, extension-line trimming) leaves two leaves whose
    # outward extensions intersect at exactly one point: the corner
    # is determined by the two edge lines, not invented.  Close only
    # when both leaves are substantial, near-perpendicular, each
    # extension is a genuine but short gap, the corner is unique for
    # both leaves, no endpoint already sits at the corner, and the
    # extension stubs cross no existing segment.  Parallel, backward,
    # long-extension, or ambiguous cases stay open.
    corner_max = min(6.0, max(2.0, 0.03 * extent))

    def _seg_cross(a, b, c, d):
        def orient(p, q, r):
            return ((q[0] - p[0]) * (r[1] - p[1])
                    - (q[1] - p[1]) * (r[0] - p[0]))
        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        return ((o1 > 1e-9) != (o2 > 1e-9)
                and (o3 > 1e-9) != (o4 > 1e-9)
                and abs(o1) > 1e-9 and abs(o2) > 1e-9
                and abs(o3) > 1e-9 and abs(o4) > 1e-9)

    for _ in range(4):
        deg = {}
        for i, (x1, y1, x2, y2) in enumerate(work):
            deg.setdefault((round(x1, 3), round(y1, 3)), []).append(i)
            deg.setdefault((round(x2, 3), round(y2, 3)), []).append(i)
        leaves = [pt for pt, idxs in deg.items() if len(idxs) == 1]
        info = {}
        for pt in leaves:
            si = deg[pt][0]
            sg = work[si]
            other = ((sg[2], sg[3])
                     if (round(sg[0], 3), round(sg[1], 3)) == pt
                     else (sg[0], sg[1]))
            ln = math.hypot(pt[0] - other[0], pt[1] - other[1])
            if ln > 0:
                info[pt] = (si, ((pt[0] - other[0]) / ln,
                                  (pt[1] - other[1]) / ln), ln)
        cands = {}
        for i, p in enumerate(leaves):
            if p not in info:
                continue
            si, u, l1 = info[p]
            for q in leaves[i + 1:]:
                if q not in info:
                    continue
                sj, v, l2 = info[q]
                # Axis-aligned leaves only: a rotated/random
                # perpendicular pair is not profile-corner evidence.
                def _axis_aligned(w):
                    return min(abs(w[0]), abs(w[1])) <= 0.02
                if si == sj or not _axis_aligned(u) \
                        or not _axis_aligned(v) \
                        or abs(u[0] * v[0] + u[1] * v[1]) > 0.02:
                    continue
                det = u[0] * (-v[1]) - u[1] * (-v[0])
                if abs(det) < 1e-9:
                    continue
                dx, dy = q[0] - p[0], q[1] - p[1]
                t = (dx * (-v[1]) - dy * (-v[0])) / det
                s_ = (u[0] * dy - u[1] * dx) / det
                if not (0.35 < t <= corner_max
                        and 0.35 < s_ <= corner_max):
                    continue
                if l1 < max(3.0, 1.5 * t) or l2 < max(3.0, 1.5 * s_):
                    continue
                corner = (p[0] + t * u[0], p[1] + t * u[1])
                if any(math.hypot(corner[0] - e[0],
                                  corner[1] - e[1]) <= 0.5
                       for e in deg):
                    continue
                stubs = [(p, corner), (q, corner)]
                crossed = False
                for a, b in stubs:
                    for sg in work:
                        c, d = (sg[0], sg[1]), (sg[2], sg[3])
                        if a in (c, d):
                            continue
                        if _seg_cross(a, b, c, d):
                            crossed = True
                            break
                    if crossed:
                        break
                if crossed:
                    continue
                cands.setdefault(p, []).append((t + s_, q, corner))
                cands.setdefault(q, []).append((t + s_, p, corner))
        added = False
        used = set()
        for p in leaves:
            if p in used or p not in cands:
                continue
            opts = sorted(cands[p])
            if len(opts) > 1 and opts[1][0] <= opts[0][0] + 0.5:
                continue  # ambiguous corner for this leaf
            _tot, q, corner = opts[0]
            if q in used:
                continue
            qopts = sorted(cands.get(q) or [])
            if not qopts or qopts[0][1] != p:
                continue
            if len(qopts) > 1 and qopts[1][0] <= qopts[0][0] + 0.5:
                continue
            work.append([p[0], p[1], corner[0], corner[1]])
            work.append([q[0], q[1], corner[0], corner[1]])
            used.add(p)
            used.add(q)
            counts["corner_closed"] = counts.get("corner_closed", 0) + 1
            added = True
        if not added:
            break

    out = [(round(s[0], 3), round(s[1], 3), round(s[2], 3), round(s[3], 3))
           for s in work]
    return out, counts


def extract_front_view_profile(
    image_path: Path,
    view_bounds: Optional[Dict[str, Any]],
    target_width_mm: float = 100.0,
) -> Optional[Dict[str, Any]]:
    """Extract outer contour polygon and inner hole polygons from the drawing's front view.

    Returns coordinates in mm centered at (0, 0) with +Y pointing UP, ready for build123d Polygon extrusion.
    """
    img = cv2.imread(str(image_path))
    if img is None:
        return None

    h_img, w_img = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    if float(np.mean(gray)) < 110:
        gray = cv2.bitwise_not(gray)

    # Crop to detected front view bounds (with slight padding) or center of drawing
    if view_bounds and view_bounds.get("w", 0) > 40 and view_bounds.get("h", 0) > 40:
        pad = 12
        x0 = max(0, int(view_bounds["x"]) - pad)
        y0 = max(0, int(view_bounds["y"]) - pad)
        x1 = min(w_img, int(view_bounds["x"] + view_bounds["w"]) + pad)
        y1 = min(h_img, int(view_bounds["y"] + view_bounds["h"]) + pad)
    else:
        x0, y0 = int(w_img * 0.05), int(h_img * 0.08)
        x1, y1 = int(w_img * 0.95), int(h_img * 0.88)

    roi = gray[y0:y1, x0:x1]
    if roi.size == 0 or roi.shape[0] < 30 or roi.shape[1] < 30:
        return None

    # Keep only strong dark solid part outlines (suppress thin gray centerlines, hatching, and dimension ticks)
    blurred = cv2.GaussianBlur(roi, (3, 3), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Close tiny gaps in dashed/anti-aliased part borders so the outer
    # silhouette is watertight. Kernel scales with the view size (a fixed
    # 5x5 over-bridges small catalog views and under-bridges large
    # scans), capped so it can only bridge dash-scale breaks, never
    # invent a missing edge across a real opening.
    ksz = int(round(min(roi.shape[:2]) * 0.012))
    ksz = max(3, min(11, ksz if ksz % 2 == 1 else ksz + 1))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksz, ksz))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_close, iterations=2)

    # Find hierarchy so we can recover inner hole contours inside the main solid body
    contours, hierarchy = cv2.findContours(closed, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or hierarchy is None:
        return None

    roi_area = float(roi.shape[0] * roi.shape[1])
    # Pick the largest external contour that isn't the entire cropped frame border
    best_idx = -1
    best_area = 0.0
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            continue  # skip holes for outer selection
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.04 or area > roi_area * 0.94:
            continue
        if area > best_area:
            best_area = area
            best_idx = i

    if best_idx < 0:
        # Fallback: take largest contour by area even if smaller
        areas = [(i, cv2.contourArea(c)) for i, c in enumerate(contours) if hierarchy[0][i][3] == -1]
        if not areas:
            return None
        best_idx, best_area = max(areas, key=lambda ia: ia[1])
        if best_area < 200:
            return None

    outer_cnt = contours[best_idx]
    bx, by, bw, bh = cv2.boundingRect(outer_cnt)
    if bw < 10 or bh < 10:
        return None

    # Simplify outer contour cleanly while preserving curves & corners
    peri = cv2.arcLength(outer_cnt, True)
    eps = max(1.2, 0.008 * peri)
    approx_outer = cv2.approxPolyDP(outer_cnt, eps, True).reshape(-1, 2)
    if len(approx_outer) < 3:
        return None

    # Scale to mm using target_width_mm across the outer contour width
    scale = float(target_width_mm) / float(bw)
    cx = bx + bw / 2.0
    cy = by + bh / 2.0

    def to_mm_pts(pts_px: np.ndarray) -> List[List[float]]:
        return [
            [round(float((px - cx) * scale), 3), round(float((cy - py) * scale), 3)]
            for px, py in pts_px
        ]

    outer_mm = to_mm_pts(approx_outer)

    # Extract meaningful inner hole contours (children of best_idx)
    holes_mm: List[List[List[float]]] = []
    child = int(hierarchy[0][best_idx][2])
    while child != -1:
        c_cnt = contours[child]
        c_area = cv2.contourArea(c_cnt)
        if best_area * 0.012 <= c_area <= best_area * 0.70:
            c_peri = cv2.arcLength(c_cnt, True)
            c_approx = cv2.approxPolyDP(c_cnt, max(1.0, 0.012 * c_peri), True).reshape(-1, 2)
            if len(c_approx) >= 4:
                holes_mm.append(to_mm_pts(c_approx))
        child = int(hierarchy[0][child][0])

    # Sort holes by area descending and cap to keep B-Rep fast and clean
    holes_mm = holes_mm[:8]

    # Circular contours (collar/flange OD and bore) as explicit
    # circles so OD/ID leaders can match geometry, not just the
    # polygon extent.  A contour qualifies only when its area and
    # radial spread agree with its enclosing circle.
    circles_mm: List[Dict[str, Any]] = []

    def _contour_circle(cnt: Any, role: str) -> None:
        (ccx, ccy), cr = cv2.minEnclosingCircle(cnt)
        if cr < 5:
            return
        area = cv2.contourArea(cnt)
        if not (0.82 <= area / (math.pi * cr * cr) <= 1.05):
            return
        pts = cnt.reshape(-1, 2).astype(float)
        radii = np.hypot(pts[:, 0] - ccx, pts[:, 1] - ccy)
        if float(np.std(radii)) > max(2.0, 0.04 * cr):
            return
        circles_mm.append({
            "cx": round(float((ccx - cx) * scale), 3),
            "cy": round(float((cy - ccy) * scale), 3),
            "diameter_mm": round(float(2.0 * cr * scale), 3),
            "radius_mm": round(float(cr * scale), 3),
            "role": role,
        })

    _contour_circle(outer_cnt, "outer")
    outer_d = circles_mm[0]["diameter_mm"] if circles_mm else None
    child = int(hierarchy[0][best_idx][2])
    while child != -1:
        before = len(circles_mm)
        _contour_circle(contours[child], "inner")
        # The inner edge of the outer stroke is not a bore.
        if outer_d is not None and len(circles_mm) > before \
                and circles_mm[-1]["diameter_mm"] > 0.92 * outer_d:
            circles_mm.pop()
        child = int(hierarchy[0][child][0])

    return {
        "outer_polygon": outer_mm,
        "hole_polygons": holes_mm,
        "width_mm": round(float(bw * scale), 2),
        "height_mm": round(float(bh * scale), 2),
        "aspect_h_over_w": round(float(bh) / float(bw), 4),
        "outer_px_w": int(bw),
        "outer_px_h": int(bh),
        "hole_count": len(holes_mm),
        "circles": circles_mm,
    }


def recover_profile_circles(
    segs: List[Seg],
    view_w: float = 0.0,
    view_h: float = 0.0,
) -> List[Dict[str, Any]]:
    """Recover full circles (incl. large OD/ID) from chord segments.

    Catalog collar/flange faces often export the outer and bore
    circles as line tessellation rather than bezier curves, so the
    segmenter's circle list is empty and OD/ID leaders match
    nothing.  A component qualifies per radius cluster when its
    bbox is square, >=10 chords have both endpoints on a common
    radius around the bbox centre, angular coverage leaves no gap
    over 60 degrees, and an algebraic circle fit to the chord
    endpoints has small residual.  Concentric OD/ID pairs sharing
    one component (joined by centre lines or knurling) yield both
    circles; there is no small-hole diameter cap.  Rectangular
    loops, arcs and centre marks never qualify.  Coordinates are in
    the input segment units.
    """
    work = [(float(x1), float(y1), float(x2), float(y2))
            for x1, y1, x2, y2 in segs
            if math.hypot(x2 - x1, y2 - y1) > 1e-6]
    if len(work) < 10:
        return []
    extent = max(view_w, view_h, 1.0)
    join_tol = min(1.0, max(0.25, 0.004 * extent))
    parent = list(range(len(work)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pts = [(s[0], s[1]) for s in work] + [(s[2], s[3]) for s in work]
    grid: Dict[Tuple[int, int], List[int]] = {}
    for i, (x, y) in enumerate(pts):
        grid.setdefault((int(math.floor(x / join_tol)),
                         int(math.floor(y / join_tol))), []).append(i)
    for (gx, gy), idxs in grid.items():
        neigh: List[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                neigh.extend(grid.get((gx + dx, gy + dy), []))
        for i in idxs:
            for j in neigh:
                if j <= i:
                    continue
                if math.hypot(pts[i][0] - pts[j][0],
                              pts[i][1] - pts[j][1]) <= join_tol:
                    ri, rj = find(i % len(work)), find(j % len(work))
                    if ri != rj:
                        parent[ri] = rj
    comps: Dict[int, List[Seg]] = {}
    for i, s in enumerate(work):
        comps.setdefault(find(i), []).append(s)

    out: List[Dict[str, Any]] = []
    for comp in comps.values():
        if len(comp) < 10:
            continue
        xs = [s[0] for s in comp] + [s[2] for s in comp]
        ys = [s[1] for s in comp] + [s[3] for s in comp]
        w, h = max(xs) - min(xs), max(ys) - min(ys)
        if w <= 0 or h <= 0 or abs(w - h) > max(0.5, 0.04 * max(w, h)):
            continue
        cx0, cy0 = 0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys))
        # Chords with both endpoints on a common radius (radial /
        # centre-line strokes and rectangle edges never qualify).
        radius_tol = max(0.25, 0.006 * max(w, h))
        chords: List[Tuple[float, Seg]] = []
        for s in comp:
            r1 = math.hypot(s[0] - cx0, s[1] - cy0)
            r2 = math.hypot(s[2] - cx0, s[3] - cy0)
            if abs(r1 - r2) <= radius_tol and r1 > 0.5:
                chords.append((0.5 * (r1 + r2), s))
        chords.sort(key=lambda t: t[0])
        clusters: List[List[Tuple[float, Seg]]] = []
        for r, s in chords:
            if clusters and r - clusters[-1][0][0] <= radius_tol:
                clusters[-1].append((r, s))
            else:
                clusters.append([(r, s)])
        for cl in clusters:
            if len(cl) < 10:
                continue
            endpoints = np.array(
                [(s[0], s[1]) for _r, s in cl]
                + [(s[2], s[3]) for _r, s in cl], dtype=float)
            # Kasa algebraic circle fit.
            x, y = endpoints[:, 0], endpoints[:, 1]
            amat = np.column_stack([2.0 * x, 2.0 * y,
                                    np.ones_like(x)])
            bvec = x ** 2 + y ** 2
            try:
                sol, *_ = np.linalg.lstsq(amat, bvec, rcond=None)
            except np.linalg.LinAlgError:
                continue
            cx, cy = float(sol[0]), float(sol[1])
            r_sq = float(sol[2]) + cx ** 2 + cy ** 2
            if r_sq <= 0:
                continue
            radius = math.sqrt(r_sq)
            if radius <= 0.5 or 2.0 * radius > max(w, h) * 1.06 + 0.5:
                continue
            if math.hypot(cx - cx0, cy - cy0) > max(1.0, 0.05 * max(w, h)):
                continue
            resid = np.abs(np.hypot(x - cx, y - cy) - radius)
            rms = float(np.sqrt(np.mean(resid ** 2)))
            if rms > max(0.4, 0.008 * radius):
                continue
            angs = sorted(
                math.degrees(math.atan2(
                    0.5 * (s[1] + s[3]) - cy,
                    0.5 * (s[0] + s[2]) - cx)) % 360.0
                for _r, s in cl)
            gaps = [b - a for a, b in zip(angs, angs[1:])]
            gaps.append(angs[0] + 360.0 - angs[-1])
            if max(gaps) > 60.0:
                continue
            cand = {
                "cx": round(cx, 3), "cy": round(cy, 3),
                "diameter": round(2.0 * radius, 3),
                "radius": round(radius, 3),
                "chord_count": len(cl),
                "coverage_gap_deg": round(max(gaps), 1),
                "fit_residual": round(rms, 4),
                "recovered": True,
            }
            if not any(math.hypot(cand["cx"] - o["cx"],
                                  cand["cy"] - o["cy"]) <= join_tol
                       and abs(cand["diameter"] - o["diameter"])
                       <= radius_tol for o in out):
                out.append(cand)
    out.sort(key=lambda c: -c["diameter"])
    return out


# ---------------------------------------------------------------------------
# Phase 15 round 6 (worker S): spurious view circles, isometric
# angle-bracket evidence, V-notch profile evidence.
# ---------------------------------------------------------------------------

def filter_spurious_view_circles(
        circles: List[Dict[str, Any]],
        view_w: float,
        view_h: float,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split view circles into kept / rejected-with-reason.

    A full circle drawn inside a view cannot exceed the view's
    smaller extent.  A low-segment-count chain whose diameter
    exceeds that extent, centred on the view, is the circumscribed
    circle through a square profile's corners (plus diagonal/V
    endpoints) -- e.g. a Ø62.9 mm "circle" at the centre of a
    45x45 mm V-block top view (profile diagonal 63.6 mm).  It is
    not a hole/bore and must not raise an outside-profile blocker.
    Circles that fit the view are always kept, however few their
    segments; an oversize circle with many segments (a genuine
    arc of a larger radius) is also kept for the caller to assign.
    Units are the caller's (pt or mm, consistent with view_w/h).
    """
    kept: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    extent = min(float(view_w), float(view_h))
    for c in circles or []:
        dia = float(c.get("diameter") or 0.0)
        seg_n = c.get("segment_count")
        cx, cy = c.get("cx"), c.get("cy")
        centred = (
            isinstance(cx, (int, float)) and isinstance(cy, (int, float))
            and abs(float(cx) - 0.5 * float(view_w)) <= 0.08 * extent
            and abs(float(cy) - 0.5 * float(view_h)) <= 0.08 * extent)
        if (dia > 1.02 * extent and centred
                and isinstance(seg_n, (int, float)) and seg_n <= 8):
            rejected.append({
                "circle": c,
                "reason": (
                    f"diameter {dia:g} exceeds view extent "
                    f"{extent:g} with only {int(seg_n)} chain "
                    "segments centred on the view — circumscribed "
                    "chain through profile corners, not a drawn "
                    "circle/hole")})
        else:
            kept.append(c)
    return kept, rejected


def isometric_angle_bracket_evidence(
        linear_dims: List[Dict[str, Any]],
        leader_dims: List[Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Angle-bracket spec from a lone isometric dimensioned view.

    Signature (all label arithmetic, no drawn-geometry guessing):
    a leg length dimensioned twice (both legs of the L), a width
    dimension, a diagonal hole-pitch chain (margin + repeated
    pitch) that closes on the leg length, a row-spacing dimension
    equal to half the width, and a hole-diameter leader.  Returns
    the determined spec plus the precise undimensioned items
    (leg thickness vs gusset thickness/position, second-leg hole
    pattern) that keep VERIFIED blocked -- an isometric view alone
    never proves those, so they are named, not invented.
    """
    vals = [float(d["value_mm"]) for d in linear_dims or []
            if isinstance(d.get("value_mm"), (int, float))
            and float(d["value_mm"]) > 0]
    if len(vals) < 6:
        return None
    from collections import Counter
    counts = Counter(round(v, 3) for v in vals)
    legs = [v for v, n in counts.items() if n >= 2 and v >= 40.0]
    if not legs:
        return None
    leg = max(legs)
    widths = [v for v in vals if 0.3 * leg <= v < leg]
    if not widths:
        return None
    width = max(widths)
    # Pitch chain: a repeated pitch p (>=3 occurrences incl. the
    # row-spacing dimension) and a margin m with m + k*p + m = leg.
    pitch = None
    margin = None
    positions: List[float] = []
    for p, n in sorted(counts.items()):
        if n < 3 or p <= 0 or p >= leg:
            continue
        for m in sorted(counts):
            if m <= 0 or m >= p:
                continue
            k = (leg - 2.0 * m) / p
            if abs(k - round(k)) <= 0.01 and round(k) >= 2:
                pitch, margin = p, m
                positions = [round(m + i * p, 3)
                             for i in range(int(round(k)) + 1)]
                break
        if pitch is not None:
            break
    if pitch is None:
        return None
    hole_dia = next(
        (float(d["value_mm"]) for d in leader_dims or []
         if d.get("kind") == "diameter"
         and isinstance(d.get("value_mm"), (int, float))), None)
    if hole_dia is None:
        return None
    row_spacing = pitch if abs(2.0 * pitch - width) <= 0.1 else None
    thickness_candidates = sorted(
        {v for v in vals if v < 0.3 * leg and v not in (pitch, margin)})
    return {
        "kind": "isometric_angle_bracket",
        "leg_mm": leg,
        "width_mm": width,
        "hole_diameter_mm": hole_dia,
        "hole_positions_mm": positions,
        "hole_rows": 2 if row_spacing else None,
        "row_spacing_mm": row_spacing,
        "thickness_candidates_mm": thickness_candidates,
        "blockers": [
            "Isometric view only (no orthogonal companion): leg "
            "thickness, gusset/rib thickness and position, and "
            "the second leg's hole pattern are not dimensioned "
            f"(small dimensions {thickness_candidates} mm are "
            "not assigned to a leg/gusset thickness) — confirm "
            "before VERIFIED; envelope "
            f"{leg:g}x{leg:g}x{width:g} mm and one leg's hole "
            f"rows (Ø{hole_dia:g} at "
            f"{positions} mm are determined."],
    }


def detect_v_notch_profile(
        polygon: List[List[float]],
        angle_deg: Optional[float] = None,
) -> Optional[Dict[str, Any]]:
    """V-block profile: rectangle with a symmetric V notch on top.

    ``polygon`` in mm (y up).  Qualifies when the outline is a
    rectangle whose top edge is replaced by two flanks meeting at
    a centred apex below the top corners, flank included angle
    matching ``angle_deg`` when given (within 2 degrees).  Returns
    envelope + notch geometry; hole/counterbore depths and variant
    selection remain the caller's blockers.
    """
    pts = [(float(p[0]), float(p[1])) for p in polygon or []]
    if len(pts) < 5:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    w, h = max(xs) - min(xs), max(ys) - min(ys)
    if w < 5.0 or h < 5.0:
        return None
    cx = 0.5 * (min(xs) + max(xs))
    top = max(ys)
    # Apex: lowest interior point near the centreline, strictly
    # below the top corners and above the base.
    interior = [p for p in pts
                if abs(p[0] - cx) <= 0.06 * w
                and min(ys) + 0.15 * h < p[1] < top - 0.08 * h]
    if not interior:
        return None
    apex = min(interior, key=lambda p: p[1])
    # Top corners at both x extremes near the top.
    corners = [p for p in pts if p[1] >= top - 0.03 * h]
    if not (any(p[0] <= min(xs) + 0.06 * w for p in corners)
            and any(p[0] >= max(xs) - 0.06 * w for p in corners)):
        return None
    depth = top - apex[1]
    half_w = 0.5 * w
    included = 2.0 * math.degrees(math.atan2(half_w, depth)) \
        if depth > 0 else 180.0
    # Flanks from the top corners to the apex: included angle at
    # the apex between the two corner directions.
    left = min(corners, key=lambda p: p[0])
    right = max(corners, key=lambda p: p[0])
    v1 = (left[0] - apex[0], left[1] - apex[1])
    v2 = (right[0] - apex[0], right[1] - apex[1])
    cos_a = (v1[0] * v2[0] + v1[1] * v2[1]) / max(
        math.hypot(*v1) * math.hypot(*v2), 1e-9)
    included = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
    if angle_deg is not None and abs(included - float(angle_deg)) > 2.0:
        return None
    return {
        "kind": "v_notch_profile",
        "width_mm": round(w, 3),
        "height_mm": round(h, 3),
        "notch_apex_mm": [round(apex[0] - min(xs), 3),
                          round(apex[1] - min(ys), 3)],
        "notch_depth_mm": round(depth, 3),
        "included_angle_deg": round(included, 2),
    }
