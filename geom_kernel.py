"""Robust computational geometry kernel, WGS84->metric projection, and spatial grid index."""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Set, Tuple

Point = Tuple[float, float]
BBox = Tuple[float, float, float, float]


def project_lonlat_to_meters(
    lon: float,
    lat: float,
    ref_lon: float,
    ref_lat: float,
) -> Point:
    """Local equirectangular tangent-plane projection from WGS84 to meters."""
    r_earth = 6378137.0
    x = math.radians(lon - ref_lon) * r_earth * math.cos(math.radians(ref_lat))
    y = math.radians(lat - ref_lat) * r_earth
    return (x, y)


def meters_per_pixel_at_scale(scale_denominator: int, dpi: float = 96.0) -> float:
    """Physical ground meters per screen pixel at given map scale denominator."""
    # 1 inch = 0.0254 m => 1 px = 0.0254 / dpi meters on paper
    return (0.0254 / dpi) * float(scale_denominator)


def clean_ring(pts: List[Point], closed: bool = True, eps: float = 1e-4) -> List[Point]:
    """Remove consecutive duplicate vertices and return clean ring."""
    if not pts:
        return []
    out: List[Point] = [pts[0]]
    for p in pts[1:]:
        if math.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > eps:
            out.append(p)
    if closed and len(out) >= 2:
        if math.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= eps:
            out.pop()
    return out


def polygon_signed_area(poly: List[Point]) -> float:
    """Shoelace signed area (positive for CCW)."""
    n = len(poly)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return 0.5 * s


def polygon_area(poly: List[Point], holes: Optional[List[List[Point]]] = None) -> float:
    """Exact polygon area subtracting inner holes."""
    a = abs(polygon_signed_area(poly))
    if holes:
        for h in holes:
            a -= abs(polygon_signed_area(h))
    return max(0.0, a)


def polygon_centroid(poly: List[Point]) -> Point:
    """Exact area-weighted centroid (falls back to average only if degenerate)."""
    n = len(poly)
    if n == 0:
        return (0.0, 0.0)
    if n < 3:
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    a2 = 0.0
    cx = 0.0
    cy = 0.0
    for i in range(n):
        x0, y0 = poly[i]
        x1, y1 = poly[(i + 1) % n]
        cross = x0 * y1 - x1 * y0
        a2 += cross
        cx += (x0 + x1) * cross
        cy += (y0 + y1) * cross
    if abs(a2) < 1e-9:
        return (sum(p[0] for p in poly) / n, sum(p[1] for p in poly) / n)
    factor = 1.0 / (3.0 * a2)
    return (cx * factor, cy * factor)


def point_in_ring(pt: Point, ring: List[Point]) -> bool:
    """Ray-casting point-in-polygon including boundary tolerance."""
    if len(ring) < 3:
        return False
    x, y = pt
    # Check boundary first
    n = len(ring)
    for i in range(n):
        if dist_pt_seg(pt, ring[i], ring[(i + 1) % n]) <= 1e-6:
            return True
    inside = False
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xinters = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1
            if x < xinters:
                inside = not inside
    return inside


def point_strictly_in_ring(pt: Point, ring: List[Point], eps: float = 1e-5) -> bool:
    """Ray-casting point-in-polygon returning False for boundary touches."""
    if len(ring) < 3:
        return False
    n = len(ring)
    for i in range(n):
        if dist_pt_seg(pt, ring[i], ring[(i + 1) % n]) <= eps:
            return False
    x, y = pt
    inside = False
    for i in range(n):
        x1, y1 = ring[i]
        x2, y2 = ring[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xinters = (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1
            if x < xinters:
                inside = not inside
    return inside


def point_strictly_in_polygon(pt: Point, poly: List[Point], holes: Optional[List[List[Point]]] = None) -> bool:
    """Check if pt lies strictly inside exterior ring and strictly outside all holes."""
    if not point_strictly_in_ring(pt, poly):
        return False
    if holes:
        for h in holes:
            if point_in_ring(pt, h):
                return False
    return True


def point_in_polygon(pt: Point, poly: List[Point], holes: Optional[List[List[Point]]] = None) -> bool:
    """Check if pt lies inside exterior ring and outside all holes."""
    if not point_in_ring(pt, poly):
        return False
    if holes:
        for h in holes:
            if point_in_ring(pt, h):
                return False
    return True


def point_on_surface(poly: List[Point], holes: Optional[List[List[Point]]] = None) -> Point:
    """Guarantee a representative point strictly inside concave/holed polygons."""
    c = polygon_centroid(poly)
    if point_in_polygon(c, poly, holes):
        return c
    if len(poly) < 3:
        return c
    ys = sorted({p[1] for p in poly})
    # Try horizontal scanlines at midpoints of distinct y coordinates
    best_pt: Optional[Point] = None
    best_span = -1.0
    n = len(poly)
    all_rings = [poly] + (holes or [])
    for k in range(len(ys) - 1):
        ymid = 0.5 * (ys[k] + ys[k + 1])
        xs: List[float] = []
        for ring in all_rings:
            rn = len(ring)
            for i in range(rn):
                x1, y1 = ring[i]
                x2, y2 = ring[(i + 1) % rn]
                if (y1 > ymid) != (y2 > ymid):
                    xi = (x2 - x1) * (ymid - y1) / (y2 - y1) + x1
                    xs.append(xi)
        xs.sort()
        for j in range(0, len(xs) - 1, 2):
            span = xs[j + 1] - xs[j]
            if span > best_span:
                cand = (0.5 * (xs[j] + xs[j + 1]), ymid)
                if point_in_polygon(cand, poly, holes):
                    best_span = span
                    best_pt = cand
    return best_pt if best_pt is not None else poly[0]


def dist_pt_seg(p: Point, a: Point, b: Point) -> float:
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    len2 = dx * dx + dy * dy
    if len2 <= 1e-12:
        return math.hypot(p[0] - ax, p[1] - ay)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / len2))
    return math.hypot(p[0] - (ax + t * dx), p[1] - (ay + t * dy))


def dist_pt_polyline(p: Point, pts: List[Point]) -> float:
    if not pts:
        return float("inf")
    if len(pts) == 1:
        return math.hypot(p[0] - pts[0][0], p[1] - pts[0][1])
    return min(dist_pt_seg(p, pts[i], pts[i + 1]) for i in range(len(pts) - 1))


def strict_seg_intersect(a: Point, b: Point, c: Point, d: Point, eps: float = 1e-7) -> bool:
    """Proper interior segment crossing only (ignores shared walls, endpoints, and T-junction touches)."""
    if max(a[0], b[0]) <= min(c[0], d[0]) + eps or max(c[0], d[0]) <= min(a[0], b[0]) + eps:
        return False
    if max(a[1], b[1]) <= min(c[1], d[1]) + eps or max(c[1], d[1]) <= min(a[1], b[1]) + eps:
        return False

    def orient(p: Point, q: Point, r: Point) -> float:
        return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def seg_intersect(a: Point, b: Point, c: Point, d: Point, eps: float = 1e-9) -> bool:
    """Robust segment intersection handling collinearity, T-junctions, and endpoint touches."""
    if max(a[0], b[0]) < min(c[0], d[0]) - eps or max(c[0], d[0]) < min(a[0], b[0]) - eps:
        return False
    if max(a[1], b[1]) < min(c[1], d[1]) - eps or max(c[1], d[1]) < min(a[1], b[1]) - eps:
        return False

    def orient(p: Point, q: Point, r: Point) -> int:
        val = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        if abs(val) <= eps:
            return 0
        return 1 if val > 0 else -1

    def on_seg(p: Point, q: Point, r: Point) -> bool:
        return (
            min(p[0], r[0]) - eps <= q[0] <= max(p[0], r[0]) + eps
            and min(p[1], r[1]) - eps <= q[1] <= max(p[1], r[1]) + eps
        )

    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)

    if o1 != o2 and o3 != o4:
        return True
    if o1 == 0 and on_seg(a, c, b):
        return True
    if o2 == 0 and on_seg(a, d, b):
        return True
    if o3 == 0 and on_seg(c, a, d):
        return True
    if o4 == 0 and on_seg(c, b, d):
        return True
    return False


def seg_seg_distance(a: Point, b: Point, c: Point, d: Point) -> float:
    if seg_intersect(a, b, c, d):
        return 0.0
    return min(
        dist_pt_seg(a, c, d),
        dist_pt_seg(b, c, d),
        dist_pt_seg(c, a, b),
        dist_pt_seg(d, a, b),
    )


def poly_bbox(poly: List[Point]) -> BBox:
    if not poly:
        return (0.0, 0.0, 0.0, 0.0)
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_overlap(a: BBox, b: BBox, margin: float = 0.0) -> bool:
    return not (
        a[2] + margin < b[0]
        or b[2] + margin < a[0]
        or a[3] + margin < b[1]
        or b[3] + margin < a[1]
    )


def poly_edge_distance(p1: List[Point], p2: List[Point]) -> float:
    """True edge-to-edge minimum distance between two polygons."""
    if len(p1) < 2 or len(p2) < 2:
        return float("inf")
    if polygons_overlap(p1, p2):
        return 0.0
    best = float("inf")
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for j in range(n2):
            d = seg_seg_distance(a, b, p2[j], p2[(j + 1) % n2])
            if d < best:
                best = d
                if best <= 1e-6:
                    return 0.0
    return best


def polygons_interior_overlap(
    p1: List[Point],
    p2: List[Point],
    h1: Optional[List[List[Point]]] = None,
    h2: Optional[List[List[Point]]] = None,
) -> bool:
    """Check positive-area interior overlap (shared walls/corners of row houses return False)."""
    if len(p1) < 3 or len(p2) < 3:
        return False
    b1 = poly_bbox(p1)
    b2 = poly_bbox(p2)
    if b1[2] <= b2[0] + 1e-6 or b2[2] <= b1[0] + 1e-6 or b1[3] <= b2[1] + 1e-6 or b2[3] <= b1[1] + 1e-6:
        return False
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for j in range(n2):
            if strict_seg_intersect(a, b, p2[j], p2[(j + 1) % n2]):
                return True
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        if point_strictly_in_polygon(a, p2, h2):
            return True
        if point_strictly_in_polygon((0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])), p2, h2):
            return True
    for j in range(n2):
        c, d = p2[j], p2[(j + 1) % n2]
        if point_strictly_in_polygon(c, p1, h1):
            return True
        if point_strictly_in_polygon((0.5 * (c[0] + d[0]), 0.5 * (c[1] + d[1])), p1, h1):
            return True
    if point_strictly_in_polygon(point_on_surface(p1, h1), p2, h2):
        return True
    if point_strictly_in_polygon(point_on_surface(p2, h2), p1, h1):
        return True
    return False


def polygons_overlap(
    p1: List[Point],
    p2: List[Point],
    h1: Optional[List[List[Point]]] = None,
    h2: Optional[List[List[Point]]] = None,
) -> bool:
    """Check true geometric intersection between two polygons (supporting holes)."""
    if len(p1) < 3 or len(p2) < 3:
        return False
    if not bbox_overlap(poly_bbox(p1), poly_bbox(p2)):
        return False
    n1, n2 = len(p1), len(p2)
    for i in range(n1):
        a, b = p1[i], p1[(i + 1) % n1]
        for j in range(n2):
            if seg_intersect(a, b, p2[j], p2[(j + 1) % n2]):
                return True
    if point_in_polygon(p1[0], p2, h2) or point_in_polygon(p2[0], p1, h1):
        return True
    # Check centroid/surface point as well in case vertex 0 lies inside a hole
    if point_in_polygon(point_on_surface(p1, h1), p2, h2):
        return True
    if point_in_polygon(point_on_surface(p2, h2), p1, h1):
        return True
    return False


def poly_intersects_polyline(poly: List[Point], pts: List[Point], clearance: float = 0.0) -> bool:
    """Check if polygon intersects or comes within clearance of a polyline."""
    if len(poly) < 3 or len(pts) < 2:
        return False
    bb_p = poly_bbox(poly)
    bb_l = poly_bbox(pts)
    if not bbox_overlap(bb_p, bb_l, margin=clearance):
        return False
    n = len(poly)
    for i in range(n):
        pa, pb = poly[i], poly[(i + 1) % n]
        for j in range(len(pts) - 1):
            if clearance <= 1e-9:
                if seg_intersect(pa, pb, pts[j], pts[j + 1]):
                    return True
            else:
                if seg_seg_distance(pa, pb, pts[j], pts[j + 1]) < clearance:
                    return True
    if point_in_ring(pts[0], poly):
        return True
    return False


def is_simple_polygon(poly: List[Point]) -> bool:
    """Validate polygon has >=3 vertices, non-zero area, and no self-intersections."""
    n = len(poly)
    if n < 3 or abs(polygon_signed_area(poly)) < 1e-4:
        return False
    if n == 3:
        return True
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = poly[j], poly[(j + 1) % n]
            if seg_intersect(a, b, c, d, eps=1e-7):
                return False
    return True


def signed_side_of_polyline(pt: Point, pts: List[Point]) -> int:
    """Compute local side (+1/-1) relative to nearest polyline segment."""
    if len(pts) < 2:
        return 1
    best_d2 = float("inf")
    best_sign = 1
    px, py = pt
    for i in range(len(pts) - 1):
        ax, ay = pts[i]
        bx, by = pts[i + 1]
        dx, dy = bx - ax, by - ay
        len2 = dx * dx + dy * dy
        if len2 <= 1e-12:
            continue
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / len2))
        qx, qy = ax + t * dx, ay + t * dy
        d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 < best_d2:
            best_d2 = d2
            cross = dx * (py - ay) - dy * (px - ax)
            best_sign = 1 if cross >= 0 else -1
    return best_sign


class SpatialGrid:
    """Uniform hash-grid spatial index for O(1) average neighborhood queries."""

    def __init__(self, cell_size: float = 48.0) -> None:
        self.cell_size = max(8.0, float(cell_size))
        self.cells: Dict[Tuple[int, int], List[str]] = {}
        self.bboxes: Dict[str, BBox] = {}

    def _cell_range(self, bb: BBox) -> Tuple[int, int, int, int]:
        cs = self.cell_size
        return (
            int(math.floor(bb[0] / cs)),
            int(math.floor(bb[1] / cs)),
            int(math.floor(bb[2] / cs)),
            int(math.floor(bb[3] / cs)),
        )

    def insert(self, fid: str, bb: BBox) -> None:
        self.bboxes[fid] = bb
        x0, y0, x1, y1 = self._cell_range(bb)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                self.cells.setdefault((gx, gy), []).append(fid)

    def remove(self, fid: str) -> None:
        bb = self.bboxes.pop(fid, None)
        if bb is None:
            return
        x0, y0, x1, y1 = self._cell_range(bb)
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                lst = self.cells.get((gx, gy))
                if lst and fid in lst:
                    lst.remove(fid)

    def update(self, fid: str, bb: BBox) -> None:
        self.remove(fid)
        self.insert(fid, bb)

    def query(self, bb: BBox, margin: float = 0.0) -> Set[str]:
        qbb = (bb[0] - margin, bb[1] - margin, bb[2] + margin, bb[3] + margin)
        x0, y0, x1, y1 = self._cell_range(qbb)
        cand: Set[str] = set()
        for gx in range(x0, x1 + 1):
            for gy in range(y0, y1 + 1):
                for fid in self.cells.get((gx, gy), ()):
                    if bbox_overlap(self.bboxes[fid], qbb):
                        cand.add(fid)
        return cand
