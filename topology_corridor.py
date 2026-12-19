"""Full-layer topological invariant checker (with swept-path check) and Topology-Safe Feasible Corridor."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

from geom_kernel import (
    Point,
    bbox_overlap,
    clean_ring,
    dist_pt_polyline,
    is_simple_polygon,
    point_in_polygon,
    poly_bbox,
    poly_edge_distance,
    poly_intersects_polyline,
    polygon_area,
    polygons_interior_overlap,
    polygons_overlap,
    seg_intersect,
    signed_side_of_polyline,
)
from models import BuildingFeature, LabelFeature, MapScene
from sweep import swept_barrier, translated

import mapgen as mg


@dataclass
class TopologyViolation:
    """Topological invariant violation across buildings, labels, or road connectivity."""

    fid: str
    vtype: str  # bank_flip | road_cross | water_intrusion | building_overlap | swept_cross | label_barrier | road_disconnect
    detail: str

    @property
    def key(self) -> Tuple[str, str, str]:
        return (self.fid, self.vtype, self.detail)


@dataclass
class TopologyReport:
    """Summary of all-layer topological invariants."""

    total_violations: int
    building_violations: int
    label_violations: int
    road_disconnects: int
    violations: List[TopologyViolation]

    @property
    def violating_fids(self) -> List[str]:
        return sorted({v.fid for v in self.violations})


@dataclass
class SafeDirection:
    """Feasible displacement direction with swept-path verified max step."""

    angle_deg: float
    dx: float
    dy: float
    max_step_px: float


@dataclass
class LabelCandidateSlot:
    """Candidate label placement slot with barrier check."""

    offset: Point
    leader_line: bool
    hits_barrier: bool
    distance_from_anchor: float


@dataclass
class CorridorContext:
    """Pre-computed Topology-Safe Feasible Corridor and allowed operators."""

    fid: str
    feature_type: str  # building | label
    safe_directions: List[SafeDirection] = field(default_factory=list)
    amalgamate_candidates: List[str] = field(default_factory=list)
    label_slots: List[LabelCandidateSlot] = field(default_factory=list)
    can_demote: bool = False


def swept_path_crosses_barriers(
    scene: MapScene,
    start_pt: Point,
    end_pt: Point,
) -> Optional[str]:
    """Check if moving from start_pt to end_pt sweeps across any waterway or non-bridge road centerline."""
    if math.hypot(end_pt[0] - start_pt[0], end_pt[1] - start_pt[1]) < 1e-4:
        return None
    for wt in scene.waters:
        if wt.kind == "line":
            pts = wt.geom
            for i in range(len(pts) - 1):
                if seg_intersect(start_pt, end_pt, pts[i], pts[i + 1]):
                    return wt.fid
        else:
            ring = wt.geom
            for i in range(len(ring)):
                if seg_intersect(start_pt, end_pt, ring[i], ring[(i + 1) % len(ring)]):
                    return wt.fid
    for rd in scene.roads:
        if rd.is_bridge or rd.is_tunnel:
            continue
        pts = rd.pts
        for i in range(len(pts) - 1):
            if seg_intersect(start_pt, end_pt, pts[i], pts[i + 1]):
                return rd.fid
    return None


def check_building_topology(
    scene: MapScene,
    b: BuildingFeature,
    prev_surface_pt: Optional[Point] = None,
) -> List[TopologyViolation]:
    """Check multi-water, multi-road, swept-path, and O(1) spatial-grid building invariants."""
    violations: List[TopologyViolation] = []
    if b.dropped or len(b.poly) < 3:
        return violations
    if not is_simple_polygon(b.poly):
        violations.append(TopologyViolation(b.fid, "invalid_poly", "Self-intersecting or degenerate polygon"))
        return violations

    sp = b.surface_point
    for px, py in b.poly:
        if px < 8 or px > scene.width - 8 or py < 62 or py > scene.height - 8:
            violations.append(TopologyViolation(b.fid, "canvas_oob", "Building moved outside safe canvas"))
            break

    # Swept-path continuous collision check (F-14)
    if prev_surface_pt is not None:
        crossed_fid = swept_path_crosses_barriers(scene, prev_surface_pt, sp)
        if crossed_fid is not None:
            violations.append(TopologyViolation(b.fid, "swept_cross", f"Swept path crossed {crossed_fid}"))

    # Water barriers (multi-river & water polygons, per-barrier side!)
    for wt in scene.waters:
        if wt.kind == "polygon":
            if polygons_overlap(b.poly, wt.geom, b.holes, wt.holes):
                violations.append(TopologyViolation(b.fid, "water_intrusion", f"Intruded water polygon {wt.fid}"))
        else:
            if wt.fid in b.barrier_sides and signed_side_of_polyline(sp, wt.geom) != b.barrier_sides[wt.fid]:
                # Verify endpoint didn't merely loop around a short segment: check swept or close proximity
                if dist_pt_polyline(sp, wt.geom) < 120.0:
                    violations.append(TopologyViolation(b.fid, "bank_flip", f"Flipped side of {wt.fid}"))
            if poly_intersects_polyline(b.poly, wt.geom, clearance=wt.width * 0.5 + 0.5):
                violations.append(TopologyViolation(b.fid, "water_intrusion", f"Intruded waterway {wt.fid}"))

    # Road barriers (all non-bridge/non-tunnel roads)
    for rd in scene.roads:
        if rd.is_bridge or rd.is_tunnel:
            continue
        if rd.fid in b.barrier_sides and signed_side_of_polyline(sp, rd.pts) != b.barrier_sides[rd.fid]:
            if dist_pt_polyline(sp, rd.pts) < 120.0:
                violations.append(TopologyViolation(b.fid, "road_cross", f"Crossed road {rd.fid}"))
                continue
        if poly_intersects_polyline(b.poly, rd.pts, clearance=rd.width * 0.5 + 0.5):
            violations.append(TopologyViolation(b.fid, "road_cross", f"Overlapped road {rd.fid}"))

    # Neighbor building interior overlap via O(1) SpatialGrid (shared walls ignored; all overlaps recorded)
    cand_fids = scene.b_grid.query(b.bbox, margin=1.0)
    for other_fid in sorted(cand_fids):
        if other_fid == b.fid:
            continue
        other = scene.get_building(other_fid)
        if other is None or other.dropped or len(other.poly) < 3:
            continue
        if polygons_interior_overlap(b.poly, other.poly, b.holes, other.holes):
            violations.append(TopologyViolation(b.fid, "building_overlap", f"Overlapped {other.fid}"))

    return violations


def check_label_topology(scene: MapScene, lb: LabelFeature) -> List[TopologyViolation]:
    """Check high-priority label barrier violations (river/arterial intrusion & excessive displacement)."""
    violations: List[TopologyViolation] = []
    if lb.dropped:
        return violations
    if lb.displacement > 68.0:
        violations.append(TopologyViolation(lb.fid, "label_barrier", "Excessive label displacement > 68px"))
    if lb.priority >= 70:
        cx, cy = lb.center
        for wt in scene.waters:
            if wt.kind == "line" and dist_pt_polyline((cx, cy), wt.geom) < wt.width * 0.5 + 2.0:
                violations.append(TopologyViolation(lb.fid, "label_barrier", f"Priority label on water {wt.fid}"))
                break
    return violations


def count_road_components(scene: MapScene) -> int:
    """Compute connected components of the road network graph."""
    adj: Dict[int, Set[int]] = {}
    for rd in scene.roads:
        if rd.node_start is not None and rd.node_end is not None:
            adj.setdefault(rd.node_start, set()).add(rd.node_end)
            adj.setdefault(rd.node_end, set()).add(rd.node_start)
    if not adj:
        return 0
    seen: Set[int] = set()
    comps = 0
    for node in adj:
        if node in seen:
            continue
        comps += 1
        stack = [node]
        seen.add(node)
        while stack:
            u = stack.pop()
            for v in adj.get(u, ()):
                if v not in seen:
                    seen.add(v)
                    stack.append(v)
    return comps


def check_all_topology(
    scene: MapScene,
    baseline_road_comps: Optional[int] = None,
    ignore_initial_b_fids: Optional[Set[str]] = None,
    allow_legacy_exemption: bool = False,
) -> TopologyReport:
    """Check buildings, priority labels, and road connectivity across the entire scene."""
    if ignore_initial_b_fids is not None and not allow_legacy_exemption:
        raise ValueError("Zero-exemption policy active: ignore_initial_b_fids must be None in production")
    b_viols: List[TopologyViolation] = []
    l_viols: List[TopologyViolation] = []
    ign = ignore_initial_b_fids or set()
    for b in scene.buildings:
        if b.fid in ign:
            continue
        b_viols.extend(check_building_topology(scene, b))
    for lb in scene.labels:
        l_viols.extend(check_label_topology(scene, lb))

    rd_disc = 0
    if baseline_road_comps is not None:
        cur_comps = count_road_components(scene)
        if cur_comps > baseline_road_comps:
            rd_disc = cur_comps - baseline_road_comps

    all_v = b_viols + l_viols
    return TopologyReport(
        total_violations=len(all_v) + rd_disc,
        building_violations=len(b_viols),
        label_violations=len(l_viols),
        road_disconnects=rd_disc,
        violations=all_v,
    )


def _dilate_3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.zeros_like(mask)
    for dy in range(3):
        for dx in range(3):
            out |= p[dy : dy + h, dx : dx + w]
    return out


def _erode_3x3(mask: np.ndarray) -> np.ndarray:
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    h, w = mask.shape
    out = np.ones_like(mask)
    for dy in range(3):
        for dx in range(3):
            out &= p[dy : dy + h, dx : dx + w]
    return out


def _trace_outer_contour(mask: np.ndarray) -> List[Tuple[int, int]]:
    """Moore-Neighbor outer contour tracing on a 2D boolean mask."""
    padded = np.pad(mask, 1, mode="constant", constant_values=False)
    ys, xs = np.nonzero(padded)
    if ys.size == 0:
        return []
    sy, sx = int(ys[0]), int(xs[0])
    # 8-neighbors clockwise starting from West: W, NW, N, NE, E, SE, S, SW
    dirs = [(0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1)]
    contour: List[Tuple[int, int]] = [(sx - 1, sy - 1)]
    cy, cx = sy, sx
    back_idx = 0  # came from West (padded[sy, sx-1] is False)
    max_steps = int(padded.shape[0] * padded.shape[1]) + 16
    first_next: Optional[Tuple[int, int]] = None

    for _ in range(max_steps):
        found = False
        for k in range(8):
            idx = (back_idx + k) % 8
            dy, dx = dirs[idx]
            ny, nx = cy + dy, cx + dx
            if padded[ny, nx]:
                if cy == sy and cx == sx and first_next is not None and (ny, nx) == first_next:
                    return contour
                if cy == sy and cx == sx and first_next is None:
                    first_next = (ny, nx)
                contour.append((nx - 1, ny - 1))
                # backtrack direction is opposite of entry step, then +1 clockwise
                back_idx = (idx + 5) % 8
                cy, cx = ny, nx
                found = True
                break
        if not found:
            break
    return contour


def build_constrained_merge_polygon(
    ba: BuildingFeature,
    bb: BuildingFeature,
    bridge_radius_px: int = 5,
) -> Tuple[Optional[List[Point]], List[List[Point]], float]:
    """Build concave-preserving morphological/bridged merge polygon, kept holes, and shape IoU."""
    pts_all = ba.poly + bb.poly
    bb_a = poly_bbox(ba.poly)
    bb_b = poly_bbox(bb.poly)
    pad = float(bridge_radius_px + 6)
    x0 = int(math.floor(min(bb_a[0], bb_b[0]) - pad))
    y0 = int(math.floor(min(bb_a[1], bb_b[1]) - pad))
    x1 = int(math.ceil(max(bb_a[2], bb_b[2]) + pad))
    y1 = int(math.ceil(max(bb_a[3], bb_b[3]) + pad))
    sc = 2
    cw = max(8, (x1 - x0) * sc)
    ch = max(8, (y1 - y0) * sc)
    if cw > 1200 or ch > 1200:
        return None, [], 0.0

    def _rast_b(b_obj: BuildingFeature) -> np.ndarray:
        im = Image.new("L", (cw, ch), 0)
        dr = ImageDraw.Draw(im)
        dr.polygon([((p[0] - x0) * sc, (p[1] - y0) * sc) for p in b_obj.poly], fill=255)
        for hr in b_obj.holes:
            dr.polygon([((p[0] - x0) * sc, (p[1] - y0) * sc) for p in hr], fill=0)
        return np.frombuffer(im.tobytes(), dtype=np.uint8).reshape((ch, cw)) > 0

    ma = _rast_b(ba)
    mb = _rast_b(bb)
    orig_union = ma | mb
    if not np.any(orig_union):
        return None, [], 0.0

    # Bridge closest vertices if disjoint, then perform gentle 3x3 morphological closing
    closed = orig_union.copy()
    if not np.any(ma & mb):
        best_d2 = float("inf")
        best_pa, best_pb = ba.poly[0], bb.poly[0]
        for pa in ba.poly:
            for pb in bb.poly:
                d2 = (pa[0] - pb[0]) ** 2 + (pa[1] - pb[1]) ** 2
                if d2 < best_d2:
                    best_d2 = d2
                    best_pa, best_pb = pa, pb
        im_br = Image.new("L", (cw, ch), 0)
        dr_br = ImageDraw.Draw(im_br)
        dr_br.line(
            [((best_pa[0] - x0) * sc, (best_pa[1] - y0) * sc), ((best_pb[0] - x0) * sc, (best_pb[1] - y0) * sc)],
            fill=255,
            width=max(4, bridge_radius_px * sc),
        )
        closed |= (np.frombuffer(im_br.tobytes(), dtype=np.uint8).reshape((ch, cw)) > 0)

    closed = _erode_3x3(_dilate_3x3(closed))
    raw_contour = _trace_outer_contour(closed)
    merged_ext: Optional[List[Point]] = None
    if len(raw_contour) >= 4:
        pts_world = [(x0 + px / sc, y0 + py / sc) for px, py in raw_contour]
        simp = mg.simplify_douglas_peucker(pts_world, tol=1.1)
        cand = clean_ring(simp, closed=True)
        if len(cand) >= 3 and is_simple_polygon(cand):
            merged_ext = cand

    if merged_ext is None:
        hull = clean_ring(mg.convex_hull(pts_all), closed=True)
        if len(hull) < 3 or not is_simple_polygon(hull):
            return None, [], 0.0
        merged_ext = hull

    kept_holes: List[List[Point]] = []
    for hr in ba.holes + bb.holes:
        if len(hr) >= 3 and all(point_in_polygon(pt, merged_ext) for pt in hr):
            kept_holes.append(list(hr))

    im_m = Image.new("L", (cw, ch), 0)
    dr_m = ImageDraw.Draw(im_m)
    dr_m.polygon([((p[0] - x0) * sc, (p[1] - y0) * sc) for p in merged_ext], fill=255)
    for hr in kept_holes:
        dr_m.polygon([((p[0] - x0) * sc, (p[1] - y0) * sc) for p in hr], fill=0)
    merged_mask = np.frombuffer(im_m.tobytes(), dtype=np.uint8).reshape((ch, cw)) > 0

    inter_cnt = int(np.count_nonzero(orig_union & merged_mask))
    union_cnt = int(np.count_nonzero(orig_union | merged_mask))
    shape_iou = inter_cnt / max(1, union_cnt)
    return merged_ext, kept_holes, round(shape_iou, 4)


def safe_merge_check(
    scene: MapScene,
    ba: BuildingFeature,
    bb: BuildingFeature,
    merged_poly: List[Point],
    kept_holes: Optional[List[List[Point]]] = None,
    shape_iou: Optional[float] = None,
    max_expansion_ratio: float = 1.35,
    min_shape_iou: float = 0.72,
) -> bool:
    """Verify morphological merge preserves shape/holes and never swallows roads/waters/3rd buildings."""
    if len(merged_poly) < 3 or not is_simple_polygon(merged_poly):
        return False
    for px, py in merged_poly:
        if px < 8.0 or px > scene.width - 8.0 or py < 62.0 or py > scene.height - 8.0:
            return False
    holes = kept_holes or []
    a_sum = max(1.0, ba.area + bb.area)
    a_new = polygon_area(merged_poly, holes)
    ratio = a_new / a_sum
    if ratio < 0.90 or ratio > max_expansion_ratio:
        return False
    if shape_iou is not None and shape_iou < min_shape_iou:
        return False
    for wt in scene.waters:
        if wt.kind == "polygon":
            if polygons_overlap(merged_poly, wt.geom, holes, wt.holes):
                return False
        else:
            if poly_intersects_polyline(merged_poly, wt.geom, clearance=wt.width * 0.5 + 0.5):
                return False
    for rd in scene.roads:
        if not rd.is_bridge and not rd.is_tunnel:
            if poly_intersects_polyline(merged_poly, rd.pts, clearance=rd.width * 0.5 + 0.5):
                return False
    cand_fids = scene.b_grid.query(poly_bbox(merged_poly), margin=1.0)
    for fid in cand_fids:
        if fid in (ba.fid, bb.fid):
            continue
        other = scene.get_building(fid)
        if other and not other.dropped and polygons_interior_overlap(merged_poly, other.poly, holes, other.holes):
            return False
    return True


def compute_feasible_corridor(
    scene: MapScene,
    fid: str,
    max_disp_px: float = 26.0,
) -> Optional[CorridorContext]:
    """Pre-compute Topology-Safe Feasible Corridor with swept-path & edge-distance checks."""
    b = scene.get_building(fid)
    if b is not None and not b.dropped:
        safe_dirs: List[SafeDirection] = []
        ox, oy = b.origin_centroid
        start_sp = b.surface_point
        orig_poly = b.poly

        for deg in range(0, 360, 45):
            rad = math.radians(deg)
            ux, uy = math.cos(rad), math.sin(rad)
            best_step = 0.0
            for step in (4.0, 8.0, 12.0, 16.0, 20.0):
                cand_poly = [(p[0] + ux * step, p[1] + uy * step) for p in orig_poly]
                b.poly = cand_poly
                cx, cy = b.centroid
                if math.hypot(cx - ox, cy - oy) > max_disp_px:
                    b.poly = orig_poly
                    break
                b.poly = orig_poly
                if not scene.legacy_sweep and swept_barrier(scene, b, ux * step, uy * step) is not None:
                    break
                old_holes = b.holes
                try:
                    b.poly = cand_poly
                    if not scene.legacy_sweep and old_holes:
                        b.holes = [translated(h, ux * step, uy * step) for h in old_holes]
                    v = check_building_topology(scene, b, prev_surface_pt=start_sp)
                finally:
                    b.poly, b.holes = orig_poly, old_holes
                if v:
                    break
                best_step = step
            if best_step >= 4.0:
                safe_dirs.append(SafeDirection(angle_deg=float(deg), dx=ux, dy=uy, max_step_px=best_step))

        amalg_scored: List[Tuple[float, str]] = []
        if not b.is_landmark:
            cand_fids = scene.b_grid.query(b.bbox, margin=12.0)
            for other_fid in cand_fids:
                if other_fid == b.fid:
                    continue
                other = scene.get_building(other_fid)
                if other is None or other.dropped or other.is_landmark:
                    continue
                if other.barrier_sides != b.barrier_sides:
                    continue
                ed = poly_edge_distance(b.poly, other.poly)
                if ed <= 8.0:
                    amalg_scored.append((ed, other.fid))
        amalg_scored.sort(key=lambda x: x[0])
        amalg_peers = [fid_p for _, fid_p in amalg_scored]

        return CorridorContext(
            fid=b.fid,
            feature_type="building",
            safe_directions=safe_dirs,
            amalgamate_candidates=amalg_peers,
            can_demote=False,
        )

    lb = scene.get_label(fid)
    if lb is not None and not lb.dropped:
        slots: List[LabelCandidateSlot] = []
        angles = list(range(0, 360, 30))
        radii = [8.0, 14.0, 22.0, 32.0, 44.0]
        for r in radii:
            for deg in angles:
                rad = math.radians(deg)
                ox = round(math.cos(rad) * r, 1)
                oy = round(math.sin(rad) * r, 1)
                cx = lb.anchor[0] + ox
                cy = lb.anchor[1] + oy
                hw, hh = lb.box_w * 0.5, lb.box_h * 0.5
                if cx - hw < 8 or cx + hw > scene.width - 8 or cy - hh < 62 or cy + hh > scene.height - 8:
                    continue
                hits_barrier = False
                for wt in scene.waters:
                    if wt.kind == "line" and dist_pt_polyline((cx, cy), wt.geom) < wt.width * 0.5 + 3.0:
                        hits_barrier = True
                        break
                if not hits_barrier:
                    for rd in scene.roads:
                        if dist_pt_polyline((cx, cy), rd.pts) < rd.width * 0.5 + 3.0:
                            hits_barrier = True
                            break
                slots.append(
                    LabelCandidateSlot(
                        offset=(ox, oy),
                        leader_line=(r >= 24.0),
                        hits_barrier=hits_barrier,
                        distance_from_anchor=r,
                    )
                )
        return CorridorContext(
            fid=lb.fid,
            feature_type="label",
            label_slots=slots,
            can_demote=(lb.priority < 55),
        )

    return None
