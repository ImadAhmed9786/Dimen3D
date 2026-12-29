"""Phase 15 round 7 worker W (performance only, behavior identical).

bridge_profile_gaps snap stage was O(pairs x cluster^2): on
FAIR3_11 (13,684 tessellated segments, median length 0.085 pt)
first segmentation took ~193 s, 190.3 s of it in endpoint
snapping.  The optimized implementation preserves pair
enumeration order, union decisions, merge selection order and
leaf-bridge choice exactly; these tests prove output equality
against a verbatim copy of the pre-round-7 implementation on
synthetic dense segment sets, plus a generous timing guard at
FAIR3_11 scale.
"""
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.services.profile_extractor import bridge_profile_gaps

Seg = Tuple[float, float, float, float]


# --- verbatim pre-round-7 reference (do not edit) --------------------

def _bridge_reference(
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
    pts = [(s[0], s[1]) for s in work] + [(s[2], s[3]) for s in work]
    parent = list(range(len(pts)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    members_of: Dict[int, List[int]] = {i: [i] for i in range(len(pts))}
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
            for j in neigh:
                if j <= i:
                    continue
                if math.hypot(pts[i][0] - pts[j][0],
                              pts[i][1] - pts[j][1]) <= snap_tol:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        # Diameter guard: transitive chaining along a
                        # dense arc/circle tessellation must not
                        # collapse the whole loop to its centroid.
                        members = members_of[ri] + members_of[rj]
                        diam = max(
                            (math.hypot(pts[a][0] - pts[b][0],
                                        pts[a][1] - pts[b][1])
                             for a in members for b in members),
                            default=0.0)
                        if diam <= snap_tol:
                            parent[ri] = rj
                            members_of[rj] = members
                            del members_of[ri]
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
    gap_max = min(2.0, max(0.75, 0.01 * extent))
    changed = True
    while changed:
        changed = False
        # Bucket by rounded direction + line offset for near-linear scan.
        buckets: Dict[Tuple[int, int], List[int]] = {}
        for i, (x1, y1, x2, y2) in enumerate(work):
            ang = math.atan2(y2 - y1, x2 - x1) % math.pi
            # Normal offset of the line from origin.
            ln = math.hypot(x2 - x1, y2 - y1)
            off = abs((x2 - x1) * y1 - (y2 - y1) * x1) / ln
            key = (int(round(ang / math.radians(1.0))),
                   int(round(off / 0.35)))
            buckets.setdefault(key, []).append(i)
        merged_idx: Optional[Tuple[int, int, List[float]]] = None
        for (ak, ok), idxs in buckets.items():
            cand = list(idxs)
            for dak in (-1, 1):
                for dok in (-1, 1):
                    cand.extend(buckets.get((ak + dak, ok + dok), []))
            for ii in idxs:
                a = work[ii]
                adx, ady = a[2] - a[0], a[3] - a[1]
                alen = math.hypot(adx, ady)
                aux, auy = adx / alen, ady / alen
                for jj in cand:
                    if jj <= ii:
                        continue
                    b = work[jj]
                    bdx, bdy = b[2] - b[0], b[3] - b[1]
                    blen = math.hypot(bdx, bdy)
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
                    break
                if merged_idx:
                    break
            if merged_idx:
                break
        if merged_idx:
            ii, jj, merged = merged_idx
            work = [s for k, s in enumerate(work) if k not in (ii, jj)]
            work.append(merged)
            counts["collinear_merged"] += 1
            changed = True

    # --- leaf-to-leaf collinear bridge ----------------------------------
    for _ in range(4):
        deg: Dict[Tuple[float, float], List[int]] = {}
        for i, (x1, y1, x2, y2) in enumerate(work):
            deg.setdefault((round(x1, 3), round(y1, 3)), []).append(i)
            deg.setdefault((round(x2, 3), round(y2, 3)), []).append(i)
        leaves = [p for p, idxs in deg.items() if len(idxs) == 1]
        added = False
        used = set()
        for li, p in enumerate(leaves):
            if p in used:
                continue
            si = deg[p][0]
            s = work[si]
            other_p = (s[2], s[3]) if (round(s[0], 3), round(s[1], 3)) == p \
                else (s[0], s[1])
            d1 = (p[0] - other_p[0], p[1] - other_p[1])
            l1 = math.hypot(*d1)
            if l1 == 0:
                continue
            best = None
            for q in leaves[li + 1:]:
                if q in used:
                    continue
                gap = math.hypot(q[0] - p[0], q[1] - p[1])
                if gap < 1e-6 or gap > gap_max:
                    continue
                sj = deg[q][0]
                if sj == si:
                    continue
                t = work[sj]
                other_q = (t[2], t[3]) if (round(t[0], 3),
                                           round(t[1], 3)) == q \
                    else (t[0], t[1])
                d2 = (q[0] - other_q[0], q[1] - other_q[1])
                l2 = math.hypot(*d2)
                if l2 == 0:
                    continue
                # Incident edges must be substantial vs the gap:
                # tessellation-chord leaves are not a broken edge.
                if min(l1, l2) < max(1.5, 1.5 * gap):
                    continue
                bridge = (q[0] - p[0], q[1] - p[1])
                # Both incident edges must point along the bridge line.
                c1 = (d1[0] * bridge[0] + d1[1] * bridge[1]) / (l1 * gap)
                c2 = -(d2[0] * bridge[0] + d2[1] * bridge[1]) / (l2 * gap)
                if c1 > 0.999 and c2 > 0.999:
                    if best is None or gap < best[0]:
                        best = (gap, q)
            if best is not None:
                _, q = best
                work.append([p[0], p[1], q[0], q[1]])
                used.add(p)
                used.add(q)
                counts["bridged"] += 1
                added = True
        if not added:
            break

    out = [(round(s[0], 3), round(s[1], 3), round(s[2], 3), round(s[3], 3))
           for s in work]
    return out, counts



# --- synthetic dense segment sets -------------------------------------

def _dense_circles(radii, step_deg, cx=80.0, cy=80.0):
    segs = []
    for r in radii:
        n = int(360.0 / step_deg)
        for i in range(n):
            a1 = math.radians(i * step_deg)
            a2 = math.radians((i + 1) * step_deg)
            segs.append((cx + r * math.cos(a1), cy + r * math.sin(a1),
                         cx + r * math.cos(a2), cy + r * math.sin(a2)))
    return segs


def _knurl(cx=80.0, cy=80.0, r_in=55.0, r_out=78.0, count=720):
    # Dense short diagonal strokes in an annulus (knurling-like):
    # endpoints far denser than snap_tol, the FAIR3_11 blowup shape.
    segs = []
    for i in range(count):
        a = 2.0 * math.pi * i / count
        for r in (r_in, 0.5 * (r_in + r_out)):
            x, y = cx + r * math.cos(a), cy + r * math.sin(a)
            segs.append((x, y, x + 0.09, y + 0.09))
            segs.append((x, y + 0.09, x + 0.09, y))
    return segs


def _assert_equal(segs, w, h):
    expected = _bridge_reference(list(segs), w, h)
    got = bridge_profile_gaps(list(segs), w, h)
    assert got == expected


def test_dense_tessellation_equality():
    segs = _dense_circles([30.0, 45.0, 60.0, 75.0], 0.5) + _knurl(count=360)
    _assert_equal(segs, 161.0, 161.0)


def test_duplicate_and_coincident_endpoints_equality():
    segs = []
    for i in range(120):
        segs.append((10.0, 10.0, 10.0 + (i % 7) * 0.05, 12.0))
        segs.append((50.0, 50.0, 50.0, 50.0))  # degenerate, dropped
    _assert_equal(segs, 100.0, 100.0)


def test_dashed_collinear_merges_equality():
    # Many dash pieces on shared lines (horizontal, vertical,
    # diagonal): repeated collinear merges, selection order matters.
    segs = []
    for row in range(12):
        y = 10.0 + row * 7.0
        x = 5.0
        for _ in range(14):
            segs.append((x, y, x + 4.0, y))
            x += 5.0  # 1.0 pt dash gap
    for col in range(8):
        x = 120.0 + col * 9.0
        y = 5.0
        for _ in range(12):
            segs.append((x, y, x, y + 5.0))
            y += 6.2
    for k in range(10):
        base = 5.0 + k * 11.0
        for s in range(8):
            t = s * 6.0
            segs.append((base + t, 150.0 + t,
                         base + t + 3.5, 150.0 + t + 3.5))
    _assert_equal(segs, 220.0, 220.0)


def test_leaf_bridges_equality():
    # Broken straight edges whose leaves must bridge, plus noise
    # leaves that must not.
    segs = []
    for row in range(20):
        y = 8.0 + row * 9.0
        segs.append((10.0, y, 40.0, y))
        segs.append((41.2, y, 75.0, y))  # 1.2 pt break, collinear
        segs.append((90.0, y, 120.0, y))
        segs.append((121.0, y + 3.0, 150.0, y + 3.0))  # offset, no bridge
    _assert_equal(segs, 200.0, 200.0)


def test_random_segment_sets_equality():
    rng = random.Random(20261229)
    for trial, (count, extent, max_len) in enumerate([
            (800, 160.0, 2.0), (800, 160.0, 30.0),
            (1500, 60.0, 1.0), (500, 400.0, 80.0)]):
        segs = []
        for _ in range(count):
            x, y = rng.uniform(0, extent), rng.uniform(0, extent)
            ang = rng.uniform(0, 2 * math.pi)
            ln = rng.uniform(0.05, max_len)
            segs.append((x, y, x + ln * math.cos(ang),
                         y + ln * math.sin(ang)))
        _assert_equal(segs, extent, extent)


def test_empty_and_tiny_inputs():
    assert bridge_profile_gaps([], 100.0, 100.0) == ([], {
        "snapped": 0, "collinear_merged": 0, "bridged": 0})
    _assert_equal([(0.0, 0.0, 0.0, 0.0)], 10.0, 10.0)
    _assert_equal([(0.0, 0.0, 5.0, 0.0)], 10.0, 10.0)


def test_fair3_11_scale_timing_guard():
    # ~14k dense tessellation segments like FAIR3_11's big view.
    # Pre-round-7 this shape took ~190 s; generous bound only.
    segs = _dense_circles([20.0, 35.0, 50.0, 65.0, 78.0], 0.25) \
        + _knurl(count=1440)
    assert len(segs) > 12000
    t0 = time.time()
    out, counts = bridge_profile_gaps(segs, 161.3, 161.2)
    elapsed = time.time() - t0
    assert out and counts["snapped"] > 0
    assert elapsed < 10.0, f"bridge_profile_gaps took {elapsed:.1f}s"
