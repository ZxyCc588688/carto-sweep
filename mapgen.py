"""mapgen - zero-dependency cartographic generalization operators.

Purpose
-------
A compact, dependency-free toolkit of the classic map-generalization
operators, written so it can drive code-drawn graphics (SVG / canvas
scenes) instead of only static GIS layers.

References (all classic, public):
- Douglas, D. H. & Peucker, T. K. (1973). Algorithms for the reduction of
  the number of points required to represent a digitized line.
- Visvalingam, M. & Whyatt, J. D. (1993). Line generalisation by repeated
  elimination of points.
- Reumann, K. & Witkam, A. P. M. (1974). Optimizing contour data.
- Topfer, F. & Pillewizer, W. (1966). The principles of selection
  (square-root law).
- Brassel, K. E. & Weibel, R. (1988). A model for automated map
  generalization (conceptual framework).
- Mandelbrot, B. B. (1967/1983). Fractal geometry of nature.
- Delaunay/Voronoi neighbourhood analysis for displacement.

All functions are pure: they never mutate their inputs and return new
lists of (x, y) tuples unless stated otherwise.
"""

from __future__ import annotations

import heapq
import math
import random

Point = tuple[float, float]
Ring = list[Point]

# ---------------------------------------------------------------- geometry

def dist(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def dist2(a: Point, b: Point) -> float:
    return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2


def point_segment_distance(p: Point, a: Point, b: Point) -> float:
    """Perpendicular distance from p to segment ab."""
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    if dx == 0.0 and dy == 0.0:
        return dist(p, a)
    t = ((p[0] - ax) * dx + (p[1] - ay) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    return dist(p, (ax + t * dx, ay + t * dy))


def triangle_area(a: Point, b: Point, c: Point) -> float:
    return abs((b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])) * 0.5


def polyline_length(pts: Ring) -> float:
    return sum(dist(pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def bbox(pts: Ring) -> tuple[float, float, float, float]:
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    return min(xs), min(ys), max(xs), max(ys)


def centroid(pts: Ring) -> Point:
    if not pts:
        return (0.0, 0.0)
    sx = sum(p[0] for p in pts)
    sy = sum(p[1] for p in pts)
    return (sx / len(pts), sy / len(pts))


# ------------------------------------------------------------ simplification

def simplify_douglas_peucker(pts: Ring, tol: float) -> Ring:
    """Douglas-Peucker: keep the points that deviate more than tol."""
    n = len(pts)
    if n < 3 or tol <= 0:
        return list(pts)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        best_d = -1.0
        best_k = -1
        for k in range(i + 1, j):
            d = point_segment_distance(pts[k], pts[i], pts[j])
            if d > best_d:
                best_d = d
                best_k = k
        if best_d > tol and best_k > 0:
            keep[best_k] = True
            stack.append((i, best_k))
            stack.append((best_k, j))
    return [p for p, k in zip(pts, keep) if k]


def simplify_visvalingam_whyatt(pts: Ring, area_tol: float) -> Ring:
    """Visvalingam-Whyatt: remove the vertex with the smallest triangle area.

    The effective area is capped so that a later removal never uses an area
    smaller than the one that justified an earlier removal.
    """
    n = len(pts)
    if n < 3 or area_tol <= 0:
        return list(pts)
    alive = [True] * n
    prev = [i - 1 for i in range(n)]
    nxt = [i + 1 for i in range(n)]
    area = [0.0] * n
    for i in range(1, n - 1):
        area[i] = triangle_area(pts[i - 1], pts[i], pts[i + 1])
    heap: list[tuple[float, int]] = [(area[i], i) for i in range(1, n - 1)]
    heapq.heapify(heap)
    while heap:
        a, i = heapq.heappop(heap)
        if not alive[i] or abs(a - area[i]) > 1e-12:
            continue
        if a >= area_tol:
            break
        alive[i] = False
        l, r = prev[i], nxt[i]
        if l >= 0:
            nxt[l] = r
        if r < n:
            prev[r] = l
        if l > 0:
            area[l] = max(triangle_area(pts[prev[l]], pts[l], pts[r]), area[l])
            heapq.heappush(heap, (area[l], l))
        if r < n - 1:
            area[r] = max(triangle_area(pts[l], pts[r], pts[nxt[r]]), area[r])
            heapq.heappush(heap, (area[r], r))
    return [p for p, k in zip(pts, alive) if k]


def simplify_reumann_witkam(pts: Ring, tol: float, lookahead: int = 6) -> Ring:
    """Reumann-Witkam: walk along the line and drop points inside a corridor."""
    n = len(pts)
    if n < 3 or tol <= 0:
        return list(pts)
    out = [pts[0]]
    i = 0
    while i < n - 2:
        j = min(i + lookahead, n - 1)
        # find the farthest forward point still inside the corridor from pts[i]
        end = i + 1
        for k in range(i + 2, j + 1):
            if point_segment_distance(pts[k], pts[i], pts[end]) > tol:
                break
            end = k
        out.append(pts[end])
        i = end
    if out[-1] != pts[-1]:
        out.append(pts[-1])
    return out


# ------------------------------------------------------------------ fractal

def fractal_dimension_divider(pts: Ring) -> float:
    """Divider (yardstick) estimate of the fractal dimension of a polyline.

    D = 1 - slope(log L(s), log s), where L(s) is the total length measured
    with a divider of step s.  Straight lines give ~1.0, a Koch curve ~1.26.
    """
    total = polyline_length(pts)
    if len(pts) < 4 or total <= 0:
        return 1.0
    steps = [total / 2 ** k for k in range(3, 9)]
    xs: list[float] = []
    ys: list[float] = []
    for s in steps:
        if s <= 0:
            continue
        # walk the polyline with a divider of step s
        n_steps = 0
        need = s
        for i in range(len(pts) - 1):
            seg = dist(pts[i], pts[i + 1])
            while seg >= need:
                seg -= need
                n_steps += 1
                need = s
            need -= seg
        if n_steps >= 4:
            xs.append(math.log(s))
            ys.append(math.log(n_steps))
    if len(xs) < 2:
        return 1.0
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den if den else 0.0
    # n(s) ~ s^-D  =>  D = -slope
    return max(1.0, min(2.0, -slope))


def fractal_dimension_box(pts: Ring, k_min: int = 4, k_max: int = 9) -> float:
    """Box-counting fractal dimension of a polyline.

    The polyline is normalized into a unit square, sampled densely at each
    raster resolution n = 2^k, and the number of occupied cells N(n) is
    counted.  For a fractal curve N(n) ~ n^D, so the slope of log N vs
    log n is the dimension.  This is more stable than the divider method on
    finite-order constructions such as a 4th-order Koch curve.
    """
    if len(pts) < 4:
        return 1.0
    x0, y0, x1, y1 = bbox(pts)
    span = max(x1 - x0, y1 - y0, 1e-9)
    xs = [(q[0] - x0) / span for q in pts]
    ys = [(q[1] - y0) / span for q in pts]
    lx: list[float] = []
    ly: list[float] = []
    for k in range(k_min, k_max + 1):
        n = 2 ** k
        cells: set[tuple[int, int]] = set()
        for i in range(len(pts) - 1):
            ax, ay = xs[i], ys[i]
            bx, by = xs[i + 1], ys[i + 1]
            seg = math.hypot(bx - ax, by - ay)
            steps = max(1, int(seg * n * 2))
            for t in range(steps + 1):
                u = t / steps
                cells.add((int((ax + (bx - ax) * u) * n), int((ay + (by - ay) * u) * n)))
        if cells:
            lx.append(math.log(n))
            ly.append(math.log(len(cells)))
    if len(lx) < 2:
        return 1.0
    m = len(lx)
    mx = sum(lx) / m
    my = sum(ly) / m
    num = sum((a - mx) * (b - my) for a, b in zip(lx, ly))
    den = sum((a - mx) ** 2 for a in lx)
    return max(1.0, min(2.0, num / den if den else 1.0))


def simplify_fractal(pts: Ring, base_tol: float, min_factor: float = 0.25) -> Ring:
    """Fractal-guided Douglas-Peucker.

    The tolerance is scaled by the curve complexity: a dimension near 1
    (straight) keeps the base tolerance, while a dimension near 2 (very
    detailed) shrinks it so the detail that defines the curve survives.
    """
    d = fractal_dimension_box(pts)
    factor = max(min_factor, min(1.0, 2.0 - d))
    return simplify_douglas_peucker(pts, base_tol * factor)


def midpoint_displacement(
    n_points: int = 257,
    roughness: float = 0.55,
    seed: int = 7,
    width: float = 800.0,
    height: float = 300.0,
) -> Ring:
    """Generate a fractal-looking coastline for tests (deterministic)."""
    rng = random.Random(seed)
    pts: list[Point] = [(0.0, height * 0.5), (width, height * 0.5)]
    displacement = height * 0.35
    while len(pts) < n_points:
        new: list[Point] = [pts[0]]
        for i in range(len(pts) - 1):
            ax, ay = pts[i]
            bx, by = pts[i + 1]
            mx, my = (ax + bx) * 0.5, (ay + by) * 0.5
            mx += (rng.random() - 0.5) * displacement
            my += (rng.random() - 0.5) * displacement
            new.append((mx, my))
            new.append(pts[i + 1])
        pts = new
        displacement *= roughness
    return pts[:n_points]


# ---------------------------------------------------------------- smoothing

def smooth_chaikin(pts: Ring, iterations: int = 2, closed: bool = False) -> Ring:
    """Chaikin corner-cutting: converges to a quadratic B-spline."""
    if len(pts) < 3 or iterations <= 0:
        return list(pts)
    out = list(pts)
    for _ in range(iterations):
        if closed:
            src = out + [out[0]]
        else:
            src = out
        new: list[Point] = []
        if not closed:
            new.append(src[0])
        for i in range(len(src) - 1):
            a, b = src[i], src[i + 1]
            new.append((a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25))
            new.append((a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75))
        if not closed:
            new.append(src[-1])
        out = new
    return out


def smooth_catmull_rom(pts: Ring, samples_per_seg: int = 8, closed: bool = False) -> Ring:
    """Catmull-Rom interpolation; passes through every original vertex."""
    n = len(pts)
    if n < 3 or samples_per_seg < 1:
        return list(pts)
    src = list(pts)
    if closed:
        src = [pts[-1]] + pts + [pts[0], pts[1]]
    else:
        src = [pts[0]] + pts + [pts[-1]]
    out: list[Point] = []
    for i in range(1, len(src) - 2):
        p0, p1, p2, p3 = src[i - 1], src[i], src[i + 1], src[i + 2]
        for s in range(samples_per_seg):
            t = s / samples_per_seg
            t2, t3 = t * t, t * t * t
            x = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * t
                       + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * t2
                       + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * t3)
            y = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * t
                       + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * t2
                       + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * t3)
            out.append((x, y))
    out.append(pts[-1] if closed else pts[-1])
    return out


def smooth_gaussian(pts: Ring, sigma: float = 2.0) -> Ring:
    """Gaussian smoothing along the polyline (endpoints fixed)."""
    n = len(pts)
    if n < 3 or sigma <= 0:
        return list(pts)
    radius = max(1, int(sigma * 2.5))
    weights = [math.exp(-(k * k) / (2 * sigma * sigma)) for k in range(-radius, radius + 1)]
    out: list[Point] = []
    for i in range(n):
        if i in (0, n - 1):
            out.append(pts[i])
            continue
        sx = sy = sw = 0.0
        for k in range(-radius, radius + 1):
            j = i + k
            if j < 0 or j >= n:
                continue
            w = weights[k + radius]
            sx += pts[j][0] * w
            sy += pts[j][1] * w
            sw += w
        out.append((sx / sw, sy / sw))
    return out


# ---------------------------------------------------------------- selection

def select_sqrt_law(
    n_source: int,
    scale_source: float,
    scale_target: float,
    k: float = 1.0,
) -> int:
    """Topfer-Pillewizer square-root selection law.

    n = k * N * sqrt(M_source / M_target)

    scale_source / scale_target are scale DENOMINATORS (e.g. 50000 for
    1:50,000).  Going to a smaller scale (larger denominator) selects fewer
    features, and the count shrinks with the square root of the ratio.
    """
    if n_source < 0:
        raise ValueError("n_source must be >= 0")
    if scale_source <= 0 or scale_target <= 0:
        raise ValueError("scale denominators must be > 0")
    return max(0, int(round(k * n_source * math.sqrt(scale_source / scale_target))))


def select_by_score(
    items: list[Point],
    scores: list[float],
    n_target: int,
) -> list[Point]:
    """Keep the n_target items with the highest scores (ties by input order)."""
    if len(items) != len(scores):
        raise ValueError("items and scores must have the same length")
    n_target = max(0, min(n_target, len(items)))
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    keep = set(order[:n_target])
    return [p for i, p in enumerate(items) if i in keep]


def select_spatial_balance(
    items: list[Point],
    scores: list[float],
    n_target: int,
    min_dist: float | None = None,
) -> list[Point]:
    """Score-ordered greedy selection with a minimum-spacing constraint.

    This is the practical analogue of "selection with distribution control":
    high-value features win, but no two selected features crowd closer than
    min_dist.  If the constraint cannot be met, it is relaxed and the
    remaining quota is filled by score.
    """
    if len(items) != len(scores):
        raise ValueError("items and scores must have the same length")
    n_target = max(0, min(n_target, len(items)))
    if n_target == 0:
        return []
    if min_dist is None:
        xs = [p[0] for p in items] or [0.0]
        ys = [p[1] for p in items] or [0.0]
        span = max(max(xs) - min(xs), max(ys) - min(ys), 1.0)
        min_dist = span / max(2.0, math.sqrt(n_target) * 3.0)
    order = sorted(range(len(items)), key=lambda i: (-scores[i], i))
    chosen: list[Point] = []
    chosen_idx: list[int] = []
    for i in order:
        p = items[i]
        if all(dist2(p, q) >= min_dist * min_dist for q in chosen):
            chosen.append(p)
            chosen_idx.append(i)
            if len(chosen) == n_target:
                return chosen
    if len(chosen) < n_target:
        for i in order:
            if i not in chosen_idx:
                chosen.append(items[i])
                chosen_idx.append(i)
                if len(chosen) == n_target:
                    break
    return chosen


# -------------------------------------------------------------- aggregation

def aggregate_grid(pts: Ring, cell: float) -> Ring:
    """Grid aggregation: one representative (mean) point per occupied cell."""
    if cell <= 0:
        return list(pts)
    buckets: dict[tuple[int, int], list[Point]] = {}
    for p in pts:
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        buckets.setdefault(key, []).append(p)
    out: list[Point] = []
    for key in sorted(buckets):
        out.append(centroid(buckets[key]))
    return out


def aggregate_clusters(pts: Ring, radius: float, max_clusters: int | None = None) -> Ring:
    """Single-linkage-ish clustering by radius; returns cluster centroids."""
    if radius <= 0 or not pts:
        return list(pts)
    remaining = list(pts)
    out: list[Point] = []
    while remaining and (max_clusters is None or len(out) < max_clusters):
        seed = remaining.pop(0)
        cluster = [seed]
        changed = True
        while changed:
            changed = False
            for p in list(remaining):
                if any(dist(p, q) <= radius for q in cluster):
                    cluster.append(p)
                    remaining.remove(p)
                    changed = True
        out.append(centroid(cluster))
    return out


# -------------------------------------------------------------- displacement

def displace_force(
    pts: Ring,
    radii: list[float],
    gap: float = 0.0,
    iterations: int = 40,
    pull: float = 0.0,
    bounds: tuple[float, float, float, float] | None = None,
) -> Ring:
    """Force-based point displacement.

    Pairs closer than r_i + r_j + gap are pushed apart along their centre
    line; a small pull toward the original position keeps the result from
    drifting.  This is the cheap analogue of agent-based displacement.
    """
    if len(pts) != len(radii):
        raise ValueError("pts and radii must have the same length")
    if not pts:
        return []
    p = [list(q) for q in pts]
    origin = [list(q) for q in pts]
    n = len(p)
    for _ in range(iterations):
        moved = False
        for i in range(n):
            for j in range(i + 1, n):
                need = radii[i] + radii[j] + gap
                d = math.hypot(p[i][0] - p[j][0], p[i][1] - p[j][1])
                if d < need and d > 1e-9:
                    push = (need - d) * 0.5
                    ux = (p[i][0] - p[j][0]) / d
                    uy = (p[i][1] - p[j][1]) / d
                    p[i][0] += ux * push
                    p[i][1] += uy * push
                    p[j][0] -= ux * push
                    p[j][1] -= uy * push
                    moved = True
        if pull > 0:
            for i in range(n):
                p[i][0] += (origin[i][0] - p[i][0]) * pull
                p[i][1] += (origin[i][1] - p[i][1]) * pull
        if bounds:
            x0, y0, x1, y1 = bounds
            for i in range(n):
                p[i][0] = max(x0, min(x1, p[i][0]))
                p[i][1] = max(y0, min(y1, p[i][1]))
        if not moved:
            break
    return [(q[0], q[1]) for q in p]


# ------------------------------------------------------------------ delaunay

def _circumcircle(a: Point, b: Point, c: Point) -> tuple[float, float, float, float]:
    """Return (cx, cy, r2) of the circumcircle, plus orientation sign."""
    ax, ay = a
    bx, by = b
    cx, cy = c
    d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(d) < 1e-12:
        return (0.0, 0.0, float("inf"), 0.0)
    ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d
    uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d
    r2 = (ax - ux) ** 2 + (ay - uy) ** 2
    ccw = 1.0 if d > 0 else -1.0
    return (ux, uy, r2, ccw)


def delaunay(pts: Ring) -> list[tuple[int, int, int]]:
    """Bowyer-Watson Delaunay triangulation, returning index triples.

    A large super-triangle is built around the points, points are inserted
    one by one, every triangle whose circumcircle contains the new point is
    removed, and the resulting cavity is re-triangulated.  Triangles that
    touch the super-triangle are dropped at the end.
    """
    n = len(pts)
    if n < 3:
        return []
    x0, y0, x1, y1 = bbox(pts)
    dx, dy = x1 - x0, y1 - y0
    dmax = max(dx, dy, 1.0) * 20.0
    midx, midy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    # super triangle vertices appended at the end
    work = list(pts) + [
        (midx - dmax, midy - dmax),
        (midx + dmax, midy - dmax),
        (midx, midy + dmax),
    ]
    si, sj, sk = n, n + 1, n + 2
    tris: list[tuple[int, int, int]] = [(si, sj, sk)]
    for pi in range(n):
        p = work[pi]
        bad: list[int] = []
        for ti, (a, b, c) in enumerate(tris):
            cx, cy, r2, _ = _circumcircle(work[a], work[b], work[c])
            if (p[0] - cx) ** 2 + (p[1] - cy) ** 2 <= r2 + 1e-9:
                bad.append(ti)
        edges: dict[tuple[int, int], int] = {}
        for ti in bad:
            a, b, c = tris[ti]
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                edges[key] = edges.get(key, 0) + 1
        for ti in sorted(bad, reverse=True):
            tris.pop(ti)
        for (u, v), count in edges.items():
            if count == 1:
                tris.append((u, v, pi))
    return [(a, b, c) for (a, b, c) in tris if a < n and b < n and c < n]


def displace_delaunay(
    pts: Ring,
    radii: list[float],
    gap: float = 0.0,
    iterations: int = 30,
) -> Ring:
    """Delaunay-neighbourhood displacement (simplified reverse-triangle idea).

    Neighbours are taken from the Delaunay triangulation rather than from all
    pairs, so only spatially adjacent symbols push each other.  Overlapping
    edges are resolved by moving both endpoints apart along the edge.
    """
    if len(pts) != len(radii):
        raise ValueError("pts and radii must have the same length")
    if len(pts) < 3:
        return displace_force(pts, radii, gap, iterations)
    p = [list(q) for q in pts]
    for _ in range(iterations):
        tri = delaunay([(q[0], q[1]) for q in p])
        moved = False
        seen: set[tuple[int, int]] = set()
        for a, b, c in tri:
            for u, v in ((a, b), (b, c), (c, a)):
                key = (u, v) if u < v else (v, u)
                if key in seen:
                    continue
                seen.add(key)
                need = radii[u] + radii[v] + gap
                d = math.hypot(p[u][0] - p[v][0], p[u][1] - p[v][1])
                if d < need and d > 1e-9:
                    push = (need - d) * 0.5
                    ux = (p[u][0] - p[v][0]) / d
                    uy = (p[u][1] - p[v][1]) / d
                    p[u][0] += ux * push
                    p[u][1] += uy * push
                    p[v][0] -= ux * push
                    p[v][1] -= uy * push
                    moved = True
        if not moved:
            break
    return [(q[0], q[1]) for q in p]


# ---------------------------------------------------------------- evaluation

def hausdorff(a: Ring, b: Ring, samples: int = 64) -> float:
    """Symmetric Hausdorff distance sampled along both polylines."""
    if not a or not b:
        return float("inf")

    def sample(pts: Ring, k: int) -> list[Point]:
        if len(pts) < 2:
            return list(pts)
        total = polyline_length(pts)
        if total <= 0:
            return [pts[0]]
        out: list[Point] = []
        step = total / k
        target = 0.0
        acc = 0.0
        cur = pts[0]
        for nxt in pts[1:]:
            seg = dist(cur, nxt)
            while acc + seg >= target and len(out) < k:
                t = (target - acc) / seg if seg > 0 else 0.0
                out.append((cur[0] + (nxt[0] - cur[0]) * t, cur[1] + (nxt[1] - cur[1]) * t))
                target += step
            acc += seg
            cur = nxt
        return out

    sa, sb = sample(a, samples), sample(b, samples)

    def directed(xs: list[Point], ys: list[Point]) -> float:
        best = 0.0
        for p in xs:
            best = max(best, min(dist(p, q) for q in ys))
        return best

    return max(directed(sa, sb), directed(sb, sa))


def length_change_ratio(before: Ring, after: Ring) -> float:
    lb = polyline_length(before)
    return (polyline_length(after) / lb) if lb > 0 else 0.0


def vertex_keep_ratio(before: Ring, after: Ring) -> float:
    return (len(after) / len(before)) if before else 0.0


# -------------------------------------------------------------------- output

def to_svg_path(pts: Ring, digits: int = 2, closed: bool = False) -> str:
    if not pts:
        return ""
    d = [f"M {pts[0][0]:.{digits}f} {pts[0][1]:.{digits}f}"]
    for p in pts[1:]:
        d.append(f"L {p[0]:.{digits}f} {p[1]:.{digits}f}")
    if closed:
        d.append("Z")
    return " ".join(d)


def to_svg_circles(pts: Ring, radii: list[float] | float, digits: int = 2) -> str:
    if isinstance(radii, (int, float)):
        radii = [float(radii)] * len(pts)
    return "\n".join(
        f'<circle cx="{p[0]:.{digits}f}" cy="{p[1]:.{digits}f}" r="{r:.{digits}f}" />'
        for p, r in zip(pts, radii)
    )


# ------------------------------------------------------------- typification

def typify_grid(pts: Ring, cell: float, keep_per_cell: int = 1) -> Ring:
    """Typification: keep representative features per grid cell.

    Dense clusters of similar symbols are reduced to a few representatives,
    preserving the overall pattern instead of deleting at random.
    """
    if cell <= 0 or keep_per_cell < 1:
        return list(pts)
    buckets: dict[tuple[int, int], list[Point]] = {}
    for p in pts:
        key = (int(math.floor(p[0] / cell)), int(math.floor(p[1] / cell)))
        buckets.setdefault(key, []).append(p)
    out: list[Point] = []
    for key in sorted(buckets):
        group = buckets[key]
        if len(group) <= keep_per_cell:
            out.extend(group)
            continue
        cx = (key[0] + 0.5) * cell
        cy = (key[1] + 0.5) * cell
        group = sorted(group, key=lambda q: (q[0] - cx) ** 2 + (q[1] - cy) ** 2)
        out.extend(group[:keep_per_cell])
    return out


# -------------------------------------------------------------------- strokes

def build_strokes(segments: list[tuple[Point, Point]], angle_tol_deg: float = 45.0) -> list[list[int]]:
    """Chain road segments into strokes by directional continuity.

    A stroke is a sequence of segments where each step turns by no more than
    angle_tol_deg at the shared node.  Strokes are the unit of selection in
    stroke-based road generalization (Thomson & Richardson, 1999 style).
    """
    if not segments:
        return []
    tol = math.radians(angle_tol_deg)

    def key(p: Point) -> tuple[float, float]:
        return (round(p[0], 6), round(p[1], 6))

    nodes: dict[tuple[float, float], list[int]] = {}
    for i, (a, b) in enumerate(segments):
        nodes.setdefault(key(a), []).append(i)
        nodes.setdefault(key(b), []).append(i)

    def turn(u: Point, v: Point, w: Point) -> float:
        a1 = math.atan2(v[1] - u[1], v[0] - u[0])
        a2 = math.atan2(w[1] - v[1], w[0] - v[0])
        d = abs(a1 - a2) % (2 * math.pi)
        return min(d, 2 * math.pi - d)

    used = [False] * len(segments)
    strokes: list[list[int]] = []
    for start in range(len(segments)):
        if used[start]:
            continue
        used[start] = True
        chain = [start]
        for direction in (1, -1):
            cur = start
            a, b = segments[cur]
            tip = b if direction == 1 else a
            base = a if direction == 1 else b
            while True:
                best = -1
                best_angle = tol
                for j in nodes.get(key(tip), []):
                    if used[j]:
                        continue
                    c, d = segments[j]
                    other = d if key(c) == key(tip) else c
                    ang = turn(base, tip, other)
                    if ang <= best_angle:
                        best_angle = ang
                        best = j
                if best < 0:
                    break
                used[best] = True
                c, d = segments[best]
                other = d if key(c) == key(tip) else c
                if direction == 1:
                    chain.append(best)
                else:
                    chain.insert(0, best)
                base, tip = tip, other
        strokes.append(chain)
    return strokes


def stroke_lengths(segments: list[tuple[Point, Point]], strokes: list[list[int]]) -> list[float]:
    return [sum(dist(segments[i][0], segments[i][1]) for i in stroke) for stroke in strokes]


def select_strokes(
    segments: list[tuple[Point, Point]],
    lengths: list[float],
    n_keep: int,
) -> list[int]:
    """Keep the n_keep longest strokes, returning their segment indices."""
    strokes = build_strokes(segments)
    ranked = sorted(range(len(strokes)), key=lambda i: -lengths[i])
    keep: list[int] = []
    for i in ranked[:n_keep]:
        keep.extend(strokes[i])
    return sorted(set(keep))


# ---------------------------------------------------------------- amalgamation

def convex_hull(pts: Ring) -> Ring:
    """Andrew monotone-chain convex hull."""
    ps = sorted(set(pts))
    if len(ps) <= 2:
        return ps

    def cross(o: Point, a: Point, b: Point) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[Point] = []
    for p in ps:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: list[Point] = []
    for p in reversed(ps):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return lower[:-1] + upper[:-1]


def amalgamate_polygons(polys: list[Ring], dist_threshold: float) -> list[Ring]:
    """Merge polygons that touch/cluster, returning one convex hull per group.

    A deliberately simple stand-in for morphological amalgamation: build a
    proximity graph between polygons, take connected components, and replace
    each component by the convex hull of its vertices.
    """
    if not polys:
        return []
    n = len(polys)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    for i in range(n):
        for j in range(i + 1, n):
            if find(i) == find(j):
                continue
            if min(dist(a, b) for a in polys[i] for b in polys[j]) <= dist_threshold:
                union(i, j)
    groups: dict[int, list[Point]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).extend(polys[i])
    return [convex_hull(g) for g in groups.values()]
