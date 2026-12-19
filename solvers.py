"""Solvers: 3 strong baselines + strictly isolated 2x2x2 factorial V2.1 solver with RealTabuList & Undo."""

from __future__ import annotations

import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from geom_kernel import dist_pt_polyline, poly_bbox, polygon_area, polygons_overlap, signed_side_of_polyline
from models import BuildingFeature, LabelFeature, MapScene, Point, UndoRecord
from sweep import swept_barrier, translated
from multislot_buffer import (
    BufferMetrics,
    ConflictPair,
    IncrementalConflictEngine,
    LAYER_BUILDING,
    LAYER_LABEL,
    run_multislot_buffer,
    run_single_slot_1pass,
)
from topology_corridor import (
    CorridorContext,
    LabelCandidateSlot,
    SafeDirection,
    TopologyReport,
    build_constrained_merge_polygon,
    check_all_topology,
    check_building_topology,
    check_label_topology,
    compute_feasible_corridor,
    count_road_components,
    safe_merge_check,
)

import mapgen as mg

W_PIXEL_OVERLAP = 1.0
W_TOPO_VIOLATION = 10000.0
W_SEMANTIC_LOSS = 12.0
W_OSCILLATION = 500.0


@dataclass
class SolverTrace:
    """Complete execution metrics for one solver run on one scene."""

    method: str
    scene_name: str
    final_scene: MapScene
    elapsed_ms: float
    iterations: int
    rollback_count: int
    aspiration_hits: int
    accepted_oscillations: int
    attempted_oscillations: int
    merged_buildings: int
    dropped_labels: int
    mean_label_disp: float
    max_label_disp: float
    mean_bldg_disp: float
    area_retention_pct: float
    accepted_energy_history: List[float] = field(default_factory=list)
    candidate_energy_history: List[float] = field(default_factory=list)
    rollback_iters: List[int] = field(default_factory=list)
    label_retention_pct: float = 100.0
    priority_retention_pct: float = 100.0
    eval_calls: int = 0
    merge_mean_area_ratio: float = 1.0
    merge_mean_shape_iou: float = 1.0
    corridor_compute_calls: int = 0
    merge_records: List[Dict[str, object]] = field(default_factory=list)


def compute_scene_energy(
    scene: MapScene,
    buf: BufferMetrics,
    topo: TopologyReport,
    osc_count: int = 0,
) -> float:
    """Compute composite energy from a given BufferMetrics (either Multi-Slot or Single-Slot proxy)."""
    pixel_term = W_PIXEL_OVERLAP * buf.weighted_conflict_pixels
    topo_term = W_TOPO_VIOLATION * topo.total_violations

    sem_cost = 0.0
    for b in scene.buildings:
        if b.dropped:
            continue
        sem_cost += b.displacement * (0.2 + 0.01 * b.priority)
        if len(b.merged_from) > 0:
            sem_cost += 0.8 * len(b.merged_from)
    for lb in scene.labels:
        if lb.dropped:
            sem_cost += 1.35 * lb.priority
        else:
            sem_cost += lb.displacement * (0.08 + 0.004 * lb.priority)

    return round(pixel_term + topo_term + W_SEMANTIC_LOSS * sem_cost + W_OSCILLATION * osc_count, 2)


def _vec_cosine(v1: Point, v2: Point) -> float:
    n1 = math.hypot(v1[0], v1[1])
    n2 = math.hypot(v2[0], v2[1])
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    return (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)


def _summarize_trace(
    method: str,
    init_scene: MapScene,
    fin_scene: MapScene,
    elapsed_ms: float,
    iterations: int,
    rollback_count: int,
    aspiration_hits: int,
    accepted_osc: int,
    attempted_osc: int,
    merged_buildings: int,
    acc_hist: List[float],
    cand_hist: List[float],
    rollback_iters: List[int],
    eval_calls: int = 0,
    merge_mean_area_ratio: float = 1.0,
    merge_mean_shape_iou: float = 1.0,
    corridor_compute_calls: int = 0,
    merge_records: Optional[List[Dict[str, object]]] = None,
) -> SolverTrace:
    l_disps = [l.displacement for l in fin_scene.labels if not l.dropped]
    b_disps = [b.displacement for b in fin_scene.buildings if not b.dropped]
    orig_area = sum(b.area_orig for b in init_scene.buildings)
    fin_area = sum(b.area for b in fin_scene.buildings if not b.dropped)
    area_ret = (fin_area / orig_area * 100.0) if orig_area > 0 else 100.0
    total_lbls = len(fin_scene.labels)
    kept_lbls = sum(1 for l in fin_scene.labels if not l.dropped)
    lbl_ret = (kept_lbls / total_lbls * 100.0) if total_lbls > 0 else 100.0
    tot_pri = sum(l.priority for l in fin_scene.labels)
    kept_pri = sum(l.priority for l in fin_scene.labels if not l.dropped)
    pri_ret = (kept_pri / tot_pri * 100.0) if tot_pri > 0 else 100.0
    return SolverTrace(
        method=method,
        scene_name=fin_scene.name,
        final_scene=fin_scene,
        elapsed_ms=round(elapsed_ms, 2),
        iterations=iterations,
        rollback_count=rollback_count,
        aspiration_hits=aspiration_hits,
        accepted_oscillations=accepted_osc,
        attempted_oscillations=attempted_osc,
        merged_buildings=merged_buildings,
        dropped_labels=total_lbls - kept_lbls,
        mean_label_disp=round(sum(l_disps) / max(1, len(l_disps)), 2),
        max_label_disp=round(max(l_disps) if l_disps else 0.0, 2),
        mean_bldg_disp=round(sum(b_disps) / max(1, len(b_disps)), 2),
        area_retention_pct=round(area_ret, 2),
        accepted_energy_history=acc_hist,
        candidate_energy_history=cand_hist,
        rollback_iters=rollback_iters,
        label_retention_pct=round(lbl_ret, 2),
        priority_retention_pct=round(pri_ret, 2),
        eval_calls=eval_calls,
        merge_mean_area_ratio=round(merge_mean_area_ratio, 4),
        merge_mean_shape_iou=round(merge_mean_shape_iou, 4),
        corridor_compute_calls=corridor_compute_calls,
        merge_records=merge_records or [],
    )


def apply_action_with_undo(scene: MapScene, action: Dict[str, object]) -> Optional[UndoRecord]:
    """Execute action in-place and return lightweight UndoRecord for atomic rollback."""
    op = str(action["op"])
    if op == "move_label":
        lb = scene.get_label(str(action["fid"]))
        if lb is None:
            return None
        rec = UndoRecord(
            kind="label",
            fid=lb.fid,
            prev_offset=lb.offset,
            prev_dropped=lb.dropped,
            prev_leader=lb.leader_line,
        )
        off = action["offset"]
        lb.offset = (float(off[0]), float(off[1]))  # type: ignore[index]
        lb.leader_line = bool(action.get("leader_line", False))
        return rec
    if op == "demote_label":
        lb = scene.get_label(str(action["fid"]))
        if lb is None:
            return None
        rec = UndoRecord(
            kind="label",
            fid=lb.fid,
            prev_offset=lb.offset,
            prev_dropped=lb.dropped,
            prev_leader=lb.leader_line,
        )
        lb.dropped = True
        return rec
    if op == "shift_building":
        b = scene.get_building(str(action["fid"]))
        if b is None:
            return None
        rec = UndoRecord(kind="building", fid=b.fid, prev_poly=list(b.poly), prev_dropped=b.dropped)
        dx, dy = float(action["dx"]), float(action["dy"])
        if not scene.legacy_sweep:
            if swept_barrier(scene, b, dx, dy) is not None:
                return None
            rec.prev_holes = b.holes
            b.holes = [translated(h, dx, dy) for h in b.holes]
        b.poly = translated(b.poly, dx, dy)
        scene.update_building_grid(b)
        return rec
    if op == "amalgamate_buildings":
        ba = scene.get_building(str(action["fid_a"]))
        bb = scene.get_building(str(action["fid_b"]))
        if ba is None or bb is None or ba.dropped or bb.dropped:
            return None
        merged_ext, kept_holes, shape_iou = build_constrained_merge_polygon(ba, bb)
        if merged_ext is None or not safe_merge_check(
            scene, ba, bb, merged_ext, kept_holes=kept_holes, shape_iou=shape_iou
        ):
            return None
        a_sum = max(1.0, ba.area + bb.area)
        a_new = polygon_area(merged_ext, kept_holes)
        area_ratio = round(a_new / a_sum, 4)
        rec = UndoRecord(
            kind="merge",
            fid=ba.fid,
            prev_poly=list(ba.poly),
            prev_holes=[list(h) for h in ba.holes],
            prev_priority=ba.priority,
            prev_merged_from=list(ba.merged_from),
            prev_origin_poly=list(ba.origin_poly),
            prev_area_orig=ba.area_orig,
            prev_barrier_sides=dict(ba.barrier_sides),
            peer_fid=bb.fid,
            peer_prev_dropped=bb.dropped,
        )
        prev_poly_a = list(ba.poly)
        prev_poly_b = list(bb.poly)
        ba.poly = merged_ext
        ba.holes = kept_holes
        ba.origin_poly = list(merged_ext)
        ba.area_orig = ba.area_orig + bb.area_orig
        ba.priority = max(ba.priority, bb.priority)
        sp_new = ba.surface_point
        new_sides: Dict[str, int] = {}
        for wt in scene.waters:
            if wt.kind == "line":
                new_sides[wt.fid] = signed_side_of_polyline(sp_new, wt.geom)
        for rd in scene.roads:
            if rd.road_class in ("arterial", "collector") and not rd.is_bridge and not rd.is_tunnel:
                new_sides[rd.fid] = signed_side_of_polyline(sp_new, rd.pts)
        ba.barrier_sides = new_sides
        if not ba.merged_from:
            ba.merged_from.append(ba.fid)
        for mf in (bb.merged_from or [bb.fid]):
            if mf not in ba.merged_from:
                ba.merged_from.append(mf)
        bb.dropped = True
        scene.update_building_grid(ba)
        scene.update_building_grid(bb)
        action["_merge_stats"] = (area_ratio, shape_iou)
        action["_merge_detail"] = {
            "fid_a": ba.fid,
            "fid_b": bb.fid,
            "area_ratio": area_ratio,
            "shape_iou": shape_iou,
            "prev_poly_a": prev_poly_a,
            "prev_poly_b": prev_poly_b,
            "merged_poly": list(merged_ext),
        }
        return rec
    return None


class RealTabuList:
    """Escalating-tenure failure memory with finite tenure, automatic expiration, and aspiration criterion."""

    def __init__(self, tenure: int = 6) -> None:
        self.tenure = tenure
        # key: (actor_fid, op_signature) -> expire_iter
        self._tabu: Dict[Tuple[str, str], int] = {}
        self._fail_counts: Dict[Tuple[str, str], int] = {}

    def add(self, actor_fid: str, op_signature: str, current_iter: int) -> None:
        k = (actor_fid, op_signature)
        cnt = self._fail_counts.get(k, 0) + 1
        self._fail_counts[k] = cnt
        eff_tenure = min(64, self.tenure * (1 << min(cnt - 1, 3)))
        self._tabu[k] = current_iter + eff_tenure

    def purge_expired(self, current_iter: int) -> None:
        expired = [k for k, exp in self._tabu.items() if current_iter >= exp]
        for k in expired:
            del self._tabu[k]

    def is_tabu(
        self,
        actor_fid: str,
        op_signature: str,
        current_iter: int,
        candidate_energy: Optional[float] = None,
        best_energy: Optional[float] = None,
    ) -> Tuple[bool, bool]:
        """Return (is_blocked, aspiration_triggered)."""
        exp = self._tabu.get((actor_fid, op_signature))
        if exp is None or current_iter >= exp:
            return False, False
        if candidate_energy is not None and best_energy is not None:
            if candidate_energy < best_energy * 0.98:
                return False, True
        return True, False

    def has_active_tabu_for(self, actor_fid: str, current_iter: int) -> bool:
        return any(f == actor_fid and exp > current_iter for (f, _), exp in self._tabu.items())


def _obstacle_aware_label_score(
    scene: MapScene,
    lb: LabelFeature,
    offset: Point,
    other_boxes: List[Tuple[str, Tuple[float, float, float, float]]],
) -> float:
    cx, cy = lb.anchor[0] + offset[0], lb.anchor[1] + offset[1]
    hw, hh = lb.box_w * 0.5, lb.box_h * 0.5
    box = (cx - hw, cy - hh, cx + hw, cy + hh)
    if box[0] < 6 or box[2] > scene.width - 6 or box[1] < 60 or box[3] > scene.height - 6:
        return 1e6
    score = math.hypot(offset[0], offset[1]) * 0.85

    for oid, ob in other_boxes:
        if oid == lb.fid:
            continue
        ix0, iy0 = max(box[0], ob[0]), max(box[1], ob[1])
        ix1, iy1 = min(box[2], ob[2]), min(box[3], ob[3])
        if ix1 > ix0 and iy1 > iy0:
            score += (ix1 - ix0) * (iy1 - iy0) * 3.8

    for wt in scene.waters:
        if wt.kind == "line":
            if dist_pt_polyline((cx, cy), wt.geom) < wt.width * 0.5 + hh + 2.0:
                score += 650.0
    for rd in scene.roads:
        if dist_pt_polyline((cx, cy), rd.pts) < rd.width * 0.5 + hh + 2.0:
            score += 480.0

    cand_bfids = scene.b_grid.query(box, margin=2.0)
    for bfid in cand_bfids:
        b = scene.get_building(bfid)
        if b is None or b.dropped:
            continue
        bb = b.bbox
        ix0, iy0 = max(box[0], bb[0]), max(box[1], bb[1])
        ix1, iy1 = min(box[2], bb[2]), min(box[3], bb[3])
        if ix1 > ix0 and iy1 > iy0:
            score += (ix1 - ix0) * (iy1 - iy0) * 2.5
    return score


class B1GreedyObsAwareSolver:
    """Strong Baseline 1: optional constrained merge + mapgen.displace_delaunay + obstacle-aware 16-slot greedy placement."""

    def __init__(self, allow_demote: bool = False, allow_merge: bool = False) -> None:
        self.allow_demote = allow_demote
        self.allow_merge = allow_merge

    def solve(self, initial_scene: MapScene) -> SolverTrace:
        t0 = time.perf_counter()
        scene = initial_scene.clone()
        merged_count = 0
        merge_ratios: List[float] = []
        merge_ious: List[float] = []
        merge_records: List[Dict[str, object]] = []
        if self.allow_merge:
            base_comps = count_road_components(scene)
            init_topo = check_all_topology(scene, baseline_road_comps=base_comps, ignore_initial_b_fids=None)
            init_viol_keys = {v.key for v in init_topo.violations}
            tried_pairs: Set[Tuple[str, str]] = set()
            for b in list(scene.buildings):
                if b.dropped or len(b.poly) < 3:
                    continue
                ctx = compute_feasible_corridor(scene, b.fid)
                if not ctx or not ctx.amalgamate_candidates:
                    continue
                for peer in ctx.amalgamate_candidates:
                    pk = (min(b.fid, peer), max(b.fid, peer))
                    if pk in tried_pairs:
                        continue
                    tried_pairs.add(pk)
                    act_m: Dict[str, object] = {"op": "amalgamate_buildings", "fid_a": b.fid, "fid_b": peer}
                    undo = apply_action_with_undo(scene, act_m)
                    if undo is None:
                        continue
                    b_cur = scene.get_building(b.fid)
                    viols = check_building_topology(scene, b_cur) if b_cur is not None else []
                    new_keys = [v.key for v in viols if v.key not in init_viol_keys]
                    if new_keys:
                        scene.rollback_undo(undo)
                        continue
                    merged_count += 1
                    mstats = act_m.get("_merge_stats")
                    if isinstance(mstats, tuple) and len(mstats) == 2:
                        merge_ratios.append(float(mstats[0]))
                        merge_ious.append(float(mstats[1]))
                    mdet = act_m.get("_merge_detail")
                    if isinstance(mdet, dict):
                        merge_records.append(mdet)
                    break

        active_b = [b for b in scene.buildings if not b.dropped]
        if active_b:
            pts = [b.centroid for b in active_b]
            radii = [14.0 if b.is_landmark else 11.0 for b in active_b]
            moved = mg.displace_delaunay(pts, radii, gap=2.0, iterations=18)
            for b, new_c in zip(active_b, moved):
                old_c = b.centroid
                dx, dy = new_c[0] - old_c[0], new_c[1] - old_c[1]
                b.poly = [(p[0] + dx, p[1] + dy) for p in b.poly]
                scene.update_building_grid(b)

        cands = [
            (round(math.cos(math.radians(deg)) * r, 1), round(math.sin(math.radians(deg)) * r, 1))
            for r in (16.0, 28.0)
            for deg in range(0, 360, 45)
        ]
        placed_boxes: List[Tuple[str, Tuple[float, float, float, float]]] = []
        eval_calls = 0
        for lb in sorted(scene.labels, key=lambda x: -x.priority):
            best_off = (0.0, 0.0)
            best_sc = float("inf")
            for ox, oy in cands:
                eval_calls += 1
                sc = _obstacle_aware_label_score(scene, lb, (ox, oy), placed_boxes)
                if sc < best_sc:
                    best_sc = sc
                    best_off = (ox, oy)
            if self.allow_demote and lb.priority < 55 and best_sc > 450.0:
                lb.dropped = True
            else:
                lb.offset = best_off
                lb.leader_line = math.hypot(best_off[0], best_off[1]) >= 24.0
                placed_boxes.append((lb.fid, lb.bbox))

        elapsed = (time.perf_counter() - t0) * 1000.0
        if self.allow_merge:
            name = "B1_Greedy_ObsAware+Merge(demote)" if self.allow_demote else "B1_Greedy_ObsAware+Merge"
        else:
            name = "B1_Greedy_ObsAware(demote)" if self.allow_demote else "B1_Greedy_ObsAware"
        mean_r = sum(merge_ratios) / len(merge_ratios) if merge_ratios else 1.0
        mean_i = sum(merge_ious) / len(merge_ious) if merge_ious else 1.0
        return _summarize_trace(
            name,
            initial_scene,
            scene,
            elapsed,
            1,
            0,
            0,
            0,
            0,
            merged_count,
            [],
            [],
            [],
            eval_calls=eval_calls,
            merge_mean_area_ratio=mean_r,
            merge_mean_shape_iou=mean_i,
            merge_records=merge_records,
        )


class B2RuleConflictGroupSolver:
    """Strong Baseline 2: Rule-based conflict group iterative label solver."""

    def __init__(self, max_iters: int = 80, allow_demote: bool = False) -> None:
        self.max_iters = max_iters
        self.allow_demote = allow_demote

    def solve(self, initial_scene: MapScene) -> SolverTrace:
        t0 = time.perf_counter()
        scene = initial_scene.clone()
        last_move: Dict[str, Point] = {}
        osc_cnt = 0
        eval_calls = 0
        cands = [
            (round(math.cos(math.radians(deg)) * r, 1), round(math.sin(math.radians(deg)) * r, 1))
            for r in (14.0, 24.0, 36.0)
            for deg in range(0, 360, 45)
        ]

        iters = 0
        for it in range(1, self.max_iters + 1):
            iters = it
            all_boxes = [(l.fid, l.bbox) for l in scene.labels if not l.dropped]
            worst_lb = None
            worst_ov = 0.0
            for i in range(len(scene.labels)):
                la = scene.labels[i]
                if la.dropped:
                    continue
                eval_calls += 1
                sc_cur = _obstacle_aware_label_score(scene, la, la.offset, all_boxes)
                if sc_cur > worst_ov and sc_cur > 40.0:
                    worst_ov = sc_cur
                    worst_lb = la
            if worst_lb is None:
                break

            best_off = worst_lb.offset
            best_sc = worst_ov
            for ox, oy in cands:
                eval_calls += 1
                sc = _obstacle_aware_label_score(scene, worst_lb, (ox, oy), all_boxes)
                if sc < best_sc:
                    best_sc = sc
                    best_off = (ox, oy)
            if best_off == worst_lb.offset:
                if self.allow_demote and worst_lb.priority < 55 and worst_ov > 450.0:
                    worst_lb.dropped = True
                    continue
                break
            mv = (best_off[0] - worst_lb.offset[0], best_off[1] - worst_lb.offset[1])
            if worst_lb.fid in last_move and _vec_cosine(last_move[worst_lb.fid], mv) < -0.5:
                osc_cnt += 1
            last_move[worst_lb.fid] = mv
            worst_lb.offset = best_off
            worst_lb.leader_line = math.hypot(best_off[0], best_off[1]) >= 24.0

        elapsed = (time.perf_counter() - t0) * 1000.0
        name = "B2_Rule_ConflictGroup(demote)" if self.allow_demote else "B2_Rule_ConflictGroup"
        return _summarize_trace(name, initial_scene, scene, elapsed, iters, 0, 0, osc_cnt, osc_cnt, 0, [], [], [], eval_calls=eval_calls)


class B3ObstacleAwareSASolver:
    """Strong Baseline 3: Full obstacle-aware Simulated Annealing with zero-deepcopy state snapshots."""

    def __init__(self, max_iters: int = 80, seed: int = 42, allow_demote: bool = False) -> None:
        self.max_iters = max_iters
        self.seed = seed
        self.allow_demote = allow_demote

    def _cost(self, scene: MapScene) -> float:
        all_boxes = [(l.fid, l.bbox) for l in scene.labels if not l.dropped]
        total = 0.0
        for lb in scene.labels:
            if lb.dropped:
                total += 1.35 * lb.priority * W_SEMANTIC_LOSS
            else:
                total += _obstacle_aware_label_score(scene, lb, lb.offset, all_boxes)
        return total

    def solve(self, initial_scene: MapScene) -> SolverTrace:
        t0 = time.perf_counter()
        rng = random.Random(self.seed)
        scene = initial_scene.clone()
        cands = [
            (round(math.cos(math.radians(deg)) * r, 1), round(math.sin(math.radians(deg)) * r, 1))
            for r in (14.0, 24.0, 36.0)
            for deg in range(0, 360, 45)
        ]
        cur_cost = self._cost(scene)
        best_state = [(lb.offset, lb.dropped, lb.leader_line) for lb in scene.labels]
        best_cost = cur_cost
        temp = 380.0
        osc_cnt = 0
        eval_calls = 1
        last_move: Dict[str, Point] = {}

        for it in range(1, self.max_iters + 1):
            active_lbls = [l for l in scene.labels if not l.dropped]
            if not active_lbls:
                break
            lb = rng.choice(active_lbls)
            old_off, old_drop, old_leader = lb.offset, lb.dropped, lb.leader_line
            if self.allow_demote and lb.priority < 55 and rng.random() < 0.12:
                lb.dropped = True
                new_off = old_off
            else:
                new_off = rng.choice(cands)
                lb.offset = new_off
                lb.leader_line = math.hypot(new_off[0], new_off[1]) >= 24.0
            eval_calls += 1
            new_cost = self._cost(scene)
            delta = new_cost - cur_cost
            if delta < 0 or rng.random() < math.exp(-delta / max(1.0, temp)):
                mv = (new_off[0] - old_off[0], new_off[1] - old_off[1])
                if not lb.dropped and lb.fid in last_move and _vec_cosine(last_move[lb.fid], mv) < -0.5:
                    osc_cnt += 1
                last_move[lb.fid] = mv
                cur_cost = new_cost
                if cur_cost < best_cost:
                    best_cost = cur_cost
                    best_state = [(l.offset, l.dropped, l.leader_line) for l in scene.labels]
            else:
                lb.offset = old_off
                lb.dropped = old_drop
                lb.leader_line = old_leader
            temp *= 0.91

        for lb, (boff, bdrop, bleader) in zip(scene.labels, best_state):
            lb.offset = boff
            lb.dropped = bdrop
            lb.leader_line = bleader

        elapsed = (time.perf_counter() - t0) * 1000.0
        prefix = "B3_ObstacleAware_SA(demote)" if self.allow_demote else "B3_ObstacleAware_SA"
        return _summarize_trace(
            f"{prefix}(seed={self.seed})",
            initial_scene,
            scene,
            elapsed,
            self.max_iters,
            0,
            0,
            osc_cnt,
            osc_cnt,
            0,
            [],
            [],
            [],
            eval_calls=eval_calls,
        )


def _unconstrained_corridor(scene: MapScene, fid: str) -> Optional[CorridorContext]:
    """Unconstrained action space when Topology Corridor is disabled."""
    b = scene.get_building(fid)
    if b is not None and not b.dropped:
        dirs = [
            SafeDirection(float(deg), math.cos(math.radians(deg)), math.sin(math.radians(deg)), 12.0)
            for deg in range(0, 360, 45)
        ]
        return CorridorContext(fid=fid, feature_type="building", safe_directions=dirs)
    lb = scene.get_label(fid)
    if lb is not None and not lb.dropped:
        slots = [
            LabelCandidateSlot(
                (round(math.cos(math.radians(deg)) * r, 1), round(math.sin(math.radians(deg)) * r, 1)),
                r >= 24.0,
                False,
                r,
            )
            for r in (16.0, 28.0, 40.0)
            for deg in range(0, 360, 45)
        ]
        return CorridorContext(fid=fid, feature_type="label", label_slots=slots, can_demote=(lb.priority < 55))
    return None


class CartoV21Solver:
    """Strictly orthogonal solver with 0% exemption set-diff gating, Top-K atomic lookahead, and escalating memory."""

    def __init__(
        self,
        use_multi_slot: bool = True,
        use_corridor: bool = True,
        use_tabu_rollback: Optional[bool] = None,
        use_atomic_rollback: Optional[bool] = None,
        use_failure_memory: Optional[bool] = None,
        allow_demote: bool = False,
        max_iters: int = 80,
        method_name: Optional[str] = None,
        use_corridor_cache: bool = True,
        lookahead_k: int = 4,
        use_lookahead: bool = True,
        use_pair_rotation: bool = True,
        allow_merge: bool = True,
        allow_building_ops: bool = True,
        strict_candidate_filter: bool = False,
    ) -> None:
        self.use_multi_slot = use_multi_slot
        self.use_corridor = use_corridor
        if use_atomic_rollback is None and use_failure_memory is None:
            fb = True if use_tabu_rollback is None else bool(use_tabu_rollback)
            self.use_atomic_rollback = fb
            self.use_failure_memory = fb
        else:
            self.use_atomic_rollback = True if use_atomic_rollback is None else bool(use_atomic_rollback)
            self.use_failure_memory = True if use_failure_memory is None else bool(use_failure_memory)
        self.allow_demote = allow_demote
        self.max_iters = max_iters
        self.use_corridor_cache = use_corridor_cache
        self.lookahead_k = max(1, lookahead_k)
        self.use_lookahead = use_lookahead
        self.use_pair_rotation = use_pair_rotation
        self.allow_merge = allow_merge
        self.allow_building_ops = allow_building_ops
        self.strict_candidate_filter = strict_candidate_filter
        self.method_name = method_name or (
            f"V21(MS={int(use_multi_slot)},Cor={int(use_corridor)},"
            f"RB={int(self.use_atomic_rollback)},Mem={int(self.use_failure_memory)})"
        )

    def _measure_internal(self, scene: MapScene) -> BufferMetrics:
        """Strictly isolate perception: use_multi_slot=False ONLY sees Single-Slot 1-Pass proxy."""
        if self.use_multi_slot:
            return run_multislot_buffer(scene, k_slots=8, min_pair_pixels=1)
        return run_single_slot_1pass(scene, min_boundary=2)

    def _feature_center(self, scene: MapScene, fid: str) -> Optional[Point]:
        b = scene.get_building(fid)
        if b is not None:
            return b.centroid
        lb = scene.get_label(fid)
        if lb is not None:
            return lb.center
        return None

    def _propose_candidates(
        self,
        scene: MapScene,
        cp: ConflictPair,
        corridors: Dict[str, CorridorContext],
        tabu: RealTabuList,
        current_iter: int,
        cur_energy: Optional[float] = None,
        best_energy: Optional[float] = None,
        max_k: int = 4,
    ) -> Tuple[List[Dict[str, object]], int]:
        fa, fb = cp.fid_a, cp.fid_b
        la = scene.get_label(fa)
        lb = scene.get_label(fb)
        ba = scene.get_building(fa)
        bb = scene.get_building(fb)
        other_boxes = [(l.fid, l.bbox) for l in scene.labels if not l.dropped]
        asp_hits = 0
        cands: List[Dict[str, object]] = []

        # 1. Label placement candidates (up to 3 best improving non-barrier slots)
        label_actors = sorted([x for x in (la, lb) if x is not None], key=lambda x: x.priority)
        for actor in label_actors:
            ctx = corridors.get(actor.fid)
            if not ctx:
                continue
            scored: List[Tuple[float, LabelCandidateSlot]] = []
            cur_sc = _obstacle_aware_label_score(scene, actor, actor.offset, other_boxes)
            for slot in ctx.label_slots:
                if self.use_corridor and slot.hits_barrier:
                    continue
                if abs(slot.offset[0] - actor.offset[0]) < 0.5 and abs(slot.offset[1] - actor.offset[1]) < 0.5:
                    continue
                sc = _obstacle_aware_label_score(scene, actor, slot.offset, other_boxes)
                sig = f"slot:{slot.offset[0]},{slot.offset[1]}"
                est_cand_e = (cur_energy - max(0.0, cur_sc - sc)) if cur_energy is not None else None
                blocked, asp = tabu.is_tabu(
                    actor.fid,
                    sig,
                    current_iter,
                    candidate_energy=est_cand_e,
                    best_energy=best_energy,
                )
                if asp:
                    asp_hits += 1
                if blocked:
                    continue
                if sc < cur_sc - 1.0 or ((not self.strict_candidate_filter) and (not self.use_atomic_rollback) and cur_sc > 300.0):
                    scored.append((sc, slot))
            scored.sort(key=lambda x: x[0])
            for _, best_slot in scored[:3]:
                cands.append(
                    {
                        "op": "move_label",
                        "fid": actor.fid,
                        "offset": best_slot.offset,
                        "leader_line": best_slot.leader_line,
                        "sig": f"slot:{best_slot.offset[0]},{best_slot.offset[1]}",
                    }
                )
                if len(cands) >= max_k:
                    return cands, asp_hits

        # 2. Building actions: constrained amalgamation + directional displacement
        if self.allow_building_ops:
            bld_actors = sorted([x for x in (ba, bb) if x is not None], key=lambda x: x.priority)
            for b_act in bld_actors:
                ctx = corridors.get(b_act.fid)
                if not ctx:
                    continue
                has_tabu = tabu.has_active_tabu_for(b_act.fid, current_iter)
                if self.allow_merge and ctx.amalgamate_candidates and (has_tabu or (ba is not None and bb is not None) or len(cands) == 0):
                    peer = cp.fid_b if b_act.fid == cp.fid_a and cp.fid_b in ctx.amalgamate_candidates else ctx.amalgamate_candidates[0]
                    sig = f"merge:{peer}"
                    blocked, asp = tabu.is_tabu(b_act.fid, sig, current_iter)
                    if asp:
                        asp_hits += 1
                    if not blocked:
                        cands.append({"op": "amalgamate_buildings", "fid_a": b_act.fid, "fid_b": peer, "sig": sig})
                        if len(cands) >= max_k:
                            return cands, asp_hits

                opp_fid = cp.fid_b if b_act.fid == cp.fid_a else cp.fid_a
                opp_pt = self._feature_center(scene, opp_fid)
                b_c = b_act.centroid
                away = (b_c[0] - opp_pt[0], b_c[1] - opp_pt[1]) if opp_pt is not None else (0.0, 0.0)

                def _dir_key(sd: SafeDirection) -> Tuple[float, float]:
                    cos_val = _vec_cosine((sd.dx, sd.dy), away) if (away[0] != 0.0 or away[1] != 0.0) else 0.0
                    return (round(cos_val, 3), sd.max_step_px)

                for sd in sorted(ctx.safe_directions, key=_dir_key, reverse=True):
                    steps = [min(12.0, sd.max_step_px)]
                    half_st = round(max(4.0, 0.5 * sd.max_step_px), 1)
                    if half_st < steps[0] - 1.0:
                        steps.append(half_st)
                    for step in steps:
                        sig = f"shift:{int(sd.angle_deg)}:{int(round(step))}"
                        blocked, asp = tabu.is_tabu(b_act.fid, sig, current_iter)
                        if asp:
                            asp_hits += 1
                        if not blocked:
                            cands.append({"op": "shift_building", "fid": b_act.fid, "dx": sd.dx * step, "dy": sd.dy * step, "sig": sig})
                            if len(cands) >= max_k:
                                return cands, asp_hits

        # 3. Demote minor crowded label ONLY when allow_demote is enabled
        if self.allow_demote:
            for actor in label_actors:
                ctx = corridors.get(actor.fid)
                if ctx and ctx.can_demote:
                    blocked, asp = tabu.is_tabu(actor.fid, "demote", current_iter)
                    if asp:
                        asp_hits += 1
                    if not blocked:
                        cands.append({"op": "demote_label", "fid": actor.fid, "sig": "demote"})
                        if len(cands) >= max_k:
                            return cands, asp_hits

        return cands, asp_hits

    def _propose_action(
        self,
        scene: MapScene,
        cp: ConflictPair,
        corridors: Dict[str, CorridorContext],
        tabu: RealTabuList,
        current_iter: int,
        cur_energy: Optional[float] = None,
        best_energy: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, object]], int]:
        cands, asp = self._propose_candidates(scene, cp, corridors, tabu, current_iter, cur_energy, best_energy, max_k=1)
        return (cands[0] if cands else None), asp

    def _local_viols(
        self,
        scene: MapScene,
        actor_fid: str,
        prev_sp: Optional[Point],
        init_viol_keys: Set[Tuple[str, str, str]],
    ) -> Tuple[int, List[Tuple[str, str, str]]]:
        """Return (all_actor_viol_count, new_viol_keys_not_in_init) with ZERO building exemption."""
        b = scene.get_building(actor_fid)
        if b is not None:
            viols = check_building_topology(scene, b, prev_surface_pt=prev_sp)
            new_keys = [v.key for v in viols if v.key not in init_viol_keys]
            return len(viols), new_keys
        lb = scene.get_label(actor_fid)
        if lb is not None:
            viols = check_label_topology(scene, lb)
            new_keys = [v.key for v in viols if v.key not in init_viol_keys]
            return len(viols), new_keys
        return 0, []

    def solve(self, initial_scene: MapScene) -> SolverTrace:
        t0 = time.perf_counter()
        scene = initial_scene.clone()
        base_road_comps = count_road_components(scene)

        # 0% building exemption: track exact initial violation keys for strict set-difference gating
        init_topo = check_all_topology(scene, baseline_road_comps=base_road_comps, ignore_initial_b_fids=None)
        init_viol_keys: Set[Tuple[str, str, str]] = {v.key for v in init_topo.violations}

        inc_engine: Optional[IncrementalConflictEngine] = (
            IncrementalConflictEngine(scene, k_slots=8) if self.use_multi_slot else None
        )
        cur_buf = inc_engine.to_buffer_metrics() if inc_engine is not None else self._measure_internal(scene)
        cur_topo = init_topo
        cur_energy = compute_scene_energy(scene, cur_buf, cur_topo, 0)
        global_best_energy = cur_energy
        eval_calls = 1

        acc_hist = [cur_energy]
        cand_hist = [cur_energy]
        rollback_iters: List[int] = []
        rollback_count = 0
        aspiration_hits = 0
        accepted_osc = 0
        attempted_osc = 0
        merged_count = 0
        corridor_compute_calls = 0
        last_move: Dict[str, Point] = {}

        tabu = RealTabuList(tenure=6)
        skipped_pairs: Set[Tuple[str, str]] = set()
        pair_fail_count: Dict[Tuple[str, str], int] = {}
        corridor_cache: Dict[str, CorridorContext] = {}
        merge_ratios: List[float] = []
        merge_ious: List[float] = []
        merge_records: List[Dict[str, object]] = []
        iters = 0

        for it in range(1, self.max_iters + 1):
            iters = it
            tabu.purge_expired(it)

            avail_pairs = [cp for cp in cur_buf.conflict_pairs if (cp.fid_a, cp.fid_b) not in skipped_pairs]
            if not avail_pairs:
                break
            if self.use_pair_rotation:
                target_pair = min(
                    avail_pairs,
                    key=lambda cp: (pair_fail_count.get((cp.fid_a, cp.fid_b), 0), -cp.weighted_score),
                )
            else:
                target_pair = max(avail_pairs, key=lambda cp: cp.weighted_score)
            pk = (target_pair.fid_a, target_pair.fid_b)

            corridors: Dict[str, CorridorContext] = {}
            for fid in (target_pair.fid_a, target_pair.fid_b):
                if self.use_corridor_cache and fid in corridor_cache:
                    corridors[fid] = corridor_cache[fid]
                else:
                    corridor_compute_calls += 1
                    ctx = compute_feasible_corridor(scene, fid) if self.use_corridor else _unconstrained_corridor(scene, fid)
                    if ctx is not None:
                        if self.use_corridor_cache:
                            corridor_cache[fid] = ctx
                        corridors[fid] = ctx

            k_lim = self.lookahead_k if self.use_lookahead else 1
            candidates, asp_delta = self._propose_candidates(
                scene,
                target_pair,
                corridors,
                tabu,
                it,
                cur_energy=cur_energy,
                best_energy=global_best_energy,
                max_k=k_lim,
            )
            aspiration_hits += asp_delta
            if not candidates:
                skipped_pairs.add(pk)
                acc_hist.append(cur_energy)
                cand_hist.append(cur_energy)
                continue

            if self.use_atomic_rollback:
                # Top-K atomic lookahead: trial each candidate in isolation, then commit the single best
                best_choice = None  # (cand_energy, action, is_osc, move_vec)
                last_cand_energy = cur_energy
                for action in candidates:
                    actor_fid = str(action.get("fid") or action.get("fid_a") or pk[0])
                    peer_fid = str(action["fid_b"]) if action["op"] == "amalgamate_buildings" else None
                    move_vec: Optional[Point] = None
                    prev_sp: Optional[Point] = None
                    if action["op"] == "move_label":
                        old_lb = scene.get_label(actor_fid)
                        if old_lb:
                            off = action["offset"]
                            move_vec = (float(off[0]) - old_lb.offset[0], float(off[1]) - old_lb.offset[1])  # type: ignore[index]
                    elif action["op"] == "shift_building":
                        move_vec = (float(action["dx"]), float(action["dy"]))
                        b_old = scene.get_building(actor_fid)
                        if b_old is not None:
                            prev_sp = b_old.surface_point

                    is_osc = move_vec is not None and actor_fid in last_move and _vec_cosine(last_move[actor_fid], move_vec) < -0.5
                    if is_osc:
                        attempted_osc += 1

                    prev_v, _ = self._local_viols(scene, actor_fid, None, init_viol_keys)
                    undo = apply_action_with_undo(scene, action)
                    if undo is None:
                        if self.use_failure_memory:
                            tabu.add(actor_fid, str(action["sig"]), it)
                        continue

                    eval_calls += 1
                    changed_fids = [actor_fid] + ([peer_fid] if peer_fid else [])
                    inc_delta = inc_engine.apply_and_update(scene, changed_fids) if inc_engine is not None else None
                    cand_buf = inc_engine.to_buffer_metrics() if inc_engine is not None else self._measure_internal(scene)
                    new_v, new_keys = self._local_viols(scene, actor_fid, prev_sp, init_viol_keys)

                    b_act = scene.get_building(actor_fid)
                    l_act = scene.get_label(actor_fid)
                    dv = new_v - prev_v
                    cand_topo = TopologyReport(
                        total_violations=max(0, cur_topo.total_violations + dv),
                        building_violations=max(0, cur_topo.building_violations + (dv if b_act is not None else 0)),
                        label_violations=max(0, cur_topo.label_violations + (dv if l_act is not None else 0)),
                        road_disconnects=cur_topo.road_disconnects,
                        violations=[],
                    )
                    cand_energy = compute_scene_energy(scene, cand_buf, cand_topo, accepted_osc + (1 if is_osc else 0))
                    last_cand_energy = cand_energy

                    # Always roll back trial cleanly before testing next candidate
                    scene.rollback_undo(undo)
                    if inc_engine is not None and inc_delta is not None:
                        inc_engine.rollback(inc_delta)

                    if len(new_keys) > 0 or cand_energy >= cur_energy - 0.5:
                        if self.use_failure_memory:
                            tabu.add(actor_fid, str(action["sig"]), it)
                        continue

                    if best_choice is None or cand_energy < best_choice[0]:
                        best_choice = (cand_energy, action, is_osc, move_vec)

                if best_choice is None:
                    cand_hist.append(last_cand_energy)
                    rollback_count += 1
                    rollback_iters.append(it)
                    if self.use_pair_rotation:
                        pair_fail_count[pk] = pair_fail_count.get(pk, 0) + 1
                        if pair_fail_count[pk] >= 3:
                            skipped_pairs.add(pk)
                    else:
                        skipped_pairs.add(pk)
                    acc_hist.append(cur_energy)
                    continue

                _, action, is_osc, move_vec = best_choice
                actor_fid = str(action.get("fid") or action.get("fid_a") or pk[0])
                peer_fid = str(action["fid_b"]) if action["op"] == "amalgamate_buildings" else None
                prev_v, _ = self._local_viols(scene, actor_fid, None, init_viol_keys)
                prev_sp = scene.get_building(actor_fid).surface_point if (action["op"] == "shift_building" and scene.get_building(actor_fid) is not None) else None
                undo_win = apply_action_with_undo(scene, action)
                if undo_win is None:
                    acc_hist.append(cur_energy)
                    cand_hist.append(cur_energy)
                    continue
                changed_fids = [actor_fid] + ([peer_fid] if peer_fid else [])
                if inc_engine is not None:
                    inc_engine.apply_and_update(scene, changed_fids)
                    cand_buf = inc_engine.to_buffer_metrics()
                else:
                    cand_buf = self._measure_internal(scene)
                new_v, _ = self._local_viols(scene, actor_fid, prev_sp, init_viol_keys)
                b_act = scene.get_building(actor_fid)
                l_act = scene.get_label(actor_fid)
                dv = new_v - prev_v
                cand_topo = TopologyReport(
                    total_violations=max(0, cur_topo.total_violations + dv),
                    building_violations=max(0, cur_topo.building_violations + (dv if b_act is not None else 0)),
                    label_violations=max(0, cur_topo.label_violations + (dv if l_act is not None else 0)),
                    road_disconnects=cur_topo.road_disconnects,
                    violations=[],
                )
                cand_energy = compute_scene_energy(scene, cand_buf, cand_topo, accepted_osc + (1 if is_osc else 0))
                cand_hist.append(cand_energy)
            else:
                # Non-rollback mode (RB=0 ablation arm): supports decoupled Top-K selection without rejection
                chosen_action = candidates[0]
                if len(candidates) > 1:
                    best_nr_choice = None  # (cand_energy, act)
                    for trial_act in candidates:
                        t_actor = str(trial_act.get("fid") or trial_act.get("fid_a") or pk[0])
                        t_peer = str(trial_act["fid_b"]) if trial_act["op"] == "amalgamate_buildings" else None
                        t_prev_v, _ = self._local_viols(scene, t_actor, None, init_viol_keys)
                        t_prev_sp = scene.get_building(t_actor).surface_point if (trial_act["op"] == "shift_building" and scene.get_building(t_actor) is not None) else None
                        t_undo = apply_action_with_undo(scene, trial_act)
                        if t_undo is None:
                            continue
                        eval_calls += 1
                        t_changed = [t_actor] + ([t_peer] if t_peer else [])
                        t_inc_d = inc_engine.apply_and_update(scene, t_changed) if inc_engine is not None else None
                        t_buf = inc_engine.to_buffer_metrics() if inc_engine is not None else self._measure_internal(scene)
                        t_new_v, _ = self._local_viols(scene, t_actor, t_prev_sp, init_viol_keys)
                        t_dv = t_new_v - t_prev_v
                        t_b = scene.get_building(t_actor)
                        t_l = scene.get_label(t_actor)
                        t_topo = TopologyReport(
                            total_violations=max(0, cur_topo.total_violations + t_dv),
                            building_violations=max(0, cur_topo.building_violations + (t_dv if t_b is not None else 0)),
                            label_violations=max(0, cur_topo.label_violations + (t_dv if t_l is not None else 0)),
                            road_disconnects=cur_topo.road_disconnects,
                            violations=[],
                        )
                        t_e = compute_scene_energy(scene, t_buf, t_topo, accepted_osc)
                        scene.rollback_undo(t_undo)
                        if inc_engine is not None and t_inc_d is not None:
                            inc_engine.rollback(t_inc_d)
                        if best_nr_choice is None or t_e < best_nr_choice[0]:
                            best_nr_choice = (t_e, trial_act)
                    if best_nr_choice is not None:
                        chosen_action = best_nr_choice[1]

                action = chosen_action
                actor_fid = str(action.get("fid") or action.get("fid_a") or pk[0])
                peer_fid = str(action["fid_b"]) if action["op"] == "amalgamate_buildings" else None
                move_vec = None
                prev_sp = None
                if action["op"] == "move_label":
                    old_lb = scene.get_label(actor_fid)
                    if old_lb:
                        off = action["offset"]
                        move_vec = (float(off[0]) - old_lb.offset[0], float(off[1]) - old_lb.offset[1])  # type: ignore[index]
                elif action["op"] == "shift_building":
                    move_vec = (float(action["dx"]), float(action["dy"]))
                    b_old = scene.get_building(actor_fid)
                    if b_old is not None:
                        prev_sp = b_old.surface_point

                is_osc = move_vec is not None and actor_fid in last_move and _vec_cosine(last_move[actor_fid], move_vec) < -0.5
                if is_osc:
                    attempted_osc += 1

                prev_v, _ = self._local_viols(scene, actor_fid, None, init_viol_keys)
                undo = apply_action_with_undo(scene, action)
                if undo is None:
                    if self.use_failure_memory:
                        tabu.add(actor_fid, str(action["sig"]), it)
                    acc_hist.append(cur_energy)
                    cand_hist.append(cur_energy)
                    continue

                eval_calls += 1
                changed_fids = [actor_fid] + ([peer_fid] if peer_fid else [])
                inc_delta = inc_engine.apply_and_update(scene, changed_fids) if inc_engine is not None else None
                cand_buf = inc_engine.to_buffer_metrics() if inc_engine is not None else self._measure_internal(scene)
                new_v, new_keys = self._local_viols(scene, actor_fid, prev_sp, init_viol_keys)
                b_act = scene.get_building(actor_fid)
                l_act = scene.get_label(actor_fid)
                dv = new_v - prev_v
                cand_topo = TopologyReport(
                    total_violations=max(0, cur_topo.total_violations + dv),
                    building_violations=max(0, cur_topo.building_violations + (dv if b_act is not None else 0)),
                    label_violations=max(0, cur_topo.label_violations + (dv if l_act is not None else 0)),
                    road_disconnects=cur_topo.road_disconnects,
                    violations=[],
                )
                cand_energy = compute_scene_energy(scene, cand_buf, cand_topo, accepted_osc + (1 if is_osc else 0))
                cand_hist.append(cand_energy)
                if (len(new_keys) > 0 or cand_energy >= cur_energy - 0.5) and self.use_failure_memory:
                    tabu.add(actor_fid, str(action["sig"]), it)

            # Accepted!
            if is_osc:
                accepted_osc += 1
            if move_vec is not None:
                last_move[actor_fid] = move_vec
            if action["op"] == "amalgamate_buildings":
                merged_count += 1
                mstats = action.get("_merge_stats")
                if isinstance(mstats, tuple) and len(mstats) == 2:
                    merge_ratios.append(float(mstats[0]))
                    merge_ious.append(float(mstats[1]))
                mdet = action.get("_merge_detail")
                if isinstance(mdet, dict):
                    merge_records.append(mdet)

            corridor_cache.pop(actor_fid, None)
            if peer_fid:
                corridor_cache.pop(peer_fid, None)
            act_center = self._feature_center(scene, actor_fid)
            if act_center is not None and self.use_corridor_cache:
                for cfid in list(corridor_cache.keys()):
                    cpt = self._feature_center(scene, cfid)
                    if cpt is not None and math.hypot(cpt[0] - act_center[0], cpt[1] - act_center[1]) <= 65.0:
                        corridor_cache.pop(cfid, None)

            cur_buf = cand_buf
            cur_topo = cand_topo
            cur_energy = cand_energy
            if cur_energy < global_best_energy:
                global_best_energy = cur_energy
            skipped_pairs = {p for p in skipped_pairs if actor_fid not in p}
            for k_p in list(pair_fail_count.keys()):
                if actor_fid in k_p:
                    pair_fail_count.pop(k_p, None)
            acc_hist.append(cur_energy)

        elapsed = (time.perf_counter() - t0) * 1000.0
        mean_m_ratio = sum(merge_ratios) / len(merge_ratios) if merge_ratios else 1.0
        mean_m_iou = sum(merge_ious) / len(merge_ious) if merge_ious else 1.0
        return _summarize_trace(
            self.method_name,
            initial_scene,
            scene,
            elapsed,
            iters,
            rollback_count,
            aspiration_hits,
            accepted_osc,
            attempted_osc,
            merged_count,
            acc_hist,
            cand_hist,
            rollback_iters,
            eval_calls=eval_calls,
            merge_mean_area_ratio=mean_m_ratio,
            merge_mean_shape_iou=mean_m_iou,
            corridor_compute_calls=corridor_compute_calls,
            merge_records=merge_records,
        )
