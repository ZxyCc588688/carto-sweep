"""Real DeepSeek LLM planner comparing unconstrained baseline vs Scheme-C verifier + S5 selector with sanitized audit logs."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

from evaluation.ground_truth import compute_independent_ground_truth
from models import MapScene
from multislot_buffer import IncrementalConflictEngine
from solvers import RealTabuList, apply_action_with_undo, compute_scene_energy
from topology_corridor import (
    TopologyReport,
    check_all_topology,
    check_building_topology,
    check_label_topology,
    compute_feasible_corridor,
    count_road_components,
)

def _load_deepseek_key():
    if os.getenv("CARTO_ALLOW_NETWORK") != "1" or not os.getenv("DEEPSEEK_API_KEY"):
        raise RuntimeError("Network disabled or missing DEEPSEEK_API_KEY")
    return os.environ["DEEPSEEK_API_KEY"]


def _append_audit_log(audit_log_path, entry):
    # This public build never persists requests, model outputs or identifiers.
    if audit_log_path:
        raise ValueError("API logging disabled in this build")


def _call_deepseek_json(
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    timeout: int = 25,
    temperature: float = 0.2,
) -> Tuple[dict, dict, float, dict]:
    """Call DeepSeek chat/completions in JSON mode and return (parsed_json, usage, latency_ms, meta)."""
    t0 = time.perf_counter()
    payload = {
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "response_format": {"type": "json_object"},
        "max_tokens": 350,
    }
    req = urllib.request.Request(
        "https://api.deepseek.com/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    opener = urllib.request.build_opener()
    with opener.open(req, timeout=timeout) as resp:
        raw = json.loads(resp.read().decode("utf-8"))
    latency = (time.perf_counter() - t0) * 1000.0
    content = raw["choices"][0]["message"]["content"]
    usage = raw.get("usage", {})
    meta = {
        "request_id": str(raw.get("id", "")),
        "model": str(raw.get("model", "")),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "raw_content": content,
    }
    return json.loads(content), usage, round(latency, 1), meta


@dataclass
class LLMRunSummary:
    """Sanitized summary of a real DeepSeek API experiment run (never stores API key)."""

    tile_id: str
    scene_name: str
    has_water: bool
    mode: str  # Unconstrained_LLM | SchemeC_Verifier+LLM_Selector
    run_idx: int
    api_calls: int
    total_tokens: int
    mean_latency_ms: float
    rejected_proposals: int
    rejected_schema_oob: int
    rejected_apply_fail: int
    rejected_topo: int
    rejected_energy: int
    api_errors: int
    initial_gt_overlap_px: float
    final_gt_overlap_px: float
    gt_reduction_pct: float
    init_union_px: float
    final_union_px: float
    union_reduction_pct: float
    init_topo_raw: int
    init_topo_clean: int
    final_topo_clean: int
    new_topo_violations: int
    dropped_labels: int
    label_retention_pct: float
    merged_buildings: int
    echoed_model: str = ""


def run_d2_unconstrained_deepseek(
    scene_in: MapScene,
    tile_id: str = "",
    max_rounds: int = 6,
    run_idx: int = 0,
    temperature: float = 0.2,
    audit_log_path: Optional[str] = None,
) -> LLMRunSummary:
    """Unconstrained baseline: LLM receives conflict summary and directly outputs coordinate edits."""
    if audit_log_path:
        raise ValueError("API logging disabled in this build")
    api_key = _load_deepseek_key()
    scene = scene_in.clone()
    base_comps = count_road_components(scene)
    init_gt = compute_independent_ground_truth(scene)

    init_topo = check_all_topology(scene, baseline_road_comps=base_comps, ignore_initial_b_fids=None)
    init_viol_keys = {v.key for v in init_topo.violations}

    api_calls = 0
    total_tokens = 0
    api_errors = 0
    echoed_model = ""
    latencies: List[float] = []

    sys_p = (
        "You are an automated cartographic label/building placement planner. "
        "Given conflicting map features and their coordinates, return a JSON object with a list "
        "'edits' of up to 3 items: each item has {'fid': str, 'dx': float, 'dy': float} to move the feature."
    )

    for rnd in range(1, max_rounds + 1):
        gt = compute_independent_ground_truth(scene)
        if not gt.gt_pairs:
            break
        sample_pairs = sorted(gt.gt_pairs)[:8]
        involved_fids = sorted({f for p in sample_pairs for f in p})
        feat_desc = []
        for fid in involved_fids[:12]:
            lb = scene.get_label(fid)
            if lb:
                feat_desc.append({"fid": fid, "type": "label", "center": lb.center, "priority": lb.priority})
            else:
                b = scene.get_building(fid)
                if b:
                    feat_desc.append({"fid": fid, "type": "building", "center": b.centroid, "priority": b.priority})

        user_p = json.dumps({"conflict_pairs": sample_pairs, "features": feat_desc}, ensure_ascii=False)
        try:
            resp, usage, lat, meta = _call_deepseek_json(api_key, sys_p, user_p, temperature=temperature)
            api_calls += 1
            echoed_model = meta.get("model", echoed_model)
            total_tokens += int(usage.get("total_tokens", 0))
            latencies.append(lat)
            applied_edits = []
            for ed in resp.get("edits", [])[:3]:
                fid = str(ed.get("fid", ""))
                dx = float(ed.get("dx", 0.0))
                dy = float(ed.get("dy", 0.0))
                lb = scene.get_label(fid)
                if lb and not lb.dropped:
                    lb.offset = (lb.offset[0] + dx, lb.offset[1] + dy)
                    lb.leader_line = lb.displacement >= 24.0
                    applied_edits.append({"fid": fid, "dx": dx, "dy": dy})
                else:
                    b = scene.get_building(fid)
                    if b and not b.dropped:
                        b.poly = [(p[0] + dx, p[1] + dy) for p in b.poly]
                        scene.update_building_grid(b)
                        applied_edits.append({"fid": fid, "dx": dx, "dy": dy})
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "Unconstrained_LLM",
                    "run_idx": run_idx,
                    "round_idx": rnd,
                    "request_id": meta["request_id"],
                    "model": meta["model"],
                    "timestamp_utc": meta["timestamp_utc"],
                    "latency_ms": lat,
                    "usage": usage,
                    "system_prompt": sys_p,
                    "user_prompt": user_p,
                    "raw_content": meta["raw_content"],
                    "decision": {"status": "applied_unconstrained", "edits": applied_edits},
                },
            )
        except Exception as exc:
            api_errors += 1
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "Unconstrained_LLM",
                    "run_idx": run_idx,
                    "round_idx": rnd,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "decision": {"status": "api_error", "error_type": type(exc).__name__},
                },
            )
            break

    fin_gt = compute_independent_ground_truth(scene)
    fin_topo = check_all_topology(scene, baseline_road_comps=base_comps, ignore_initial_b_fids=None)
    fin_viol_keys = {v.key for v in fin_topo.violations}
    new_topo = len(fin_viol_keys - init_viol_keys)
    red = (init_gt.total_gt_overlap_px - fin_gt.total_gt_overlap_px) / max(1.0, init_gt.total_gt_overlap_px) * 100.0
    u_red = (init_gt.union_gt_overlap_px - fin_gt.union_gt_overlap_px) / max(1.0, init_gt.union_gt_overlap_px) * 100.0
    tot_l = len(scene.labels)
    dropped_l = sum(1 for l in scene.labels if l.dropped)
    return LLMRunSummary(
        tile_id=tile_id,
        scene_name=scene.name,
        has_water=bool(scene.waters),
        mode="Unconstrained_LLM",
        run_idx=run_idx,
        api_calls=api_calls,
        total_tokens=total_tokens,
        mean_latency_ms=round(sum(latencies) / max(1, len(latencies)), 1),
        rejected_proposals=0,
        rejected_schema_oob=0,
        rejected_apply_fail=0,
        rejected_topo=0,
        rejected_energy=0,
        api_errors=api_errors,
        initial_gt_overlap_px=init_gt.total_gt_overlap_px,
        final_gt_overlap_px=fin_gt.total_gt_overlap_px,
        gt_reduction_pct=round(red, 2),
        init_union_px=init_gt.union_gt_overlap_px,
        final_union_px=fin_gt.union_gt_overlap_px,
        union_reduction_pct=round(u_red, 2),
        init_topo_raw=init_topo.total_violations,
        init_topo_clean=init_topo.total_violations,
        final_topo_clean=fin_topo.total_violations,
        new_topo_violations=new_topo,
        dropped_labels=dropped_l,
        label_retention_pct=round((tot_l - dropped_l) / max(1, tot_l) * 100.0, 2),
        merged_buildings=sum(1 for b in scene.buildings if len(b.merged_from) > 0),
        echoed_model=echoed_model,
    )


def _local_new_viol_keys(
    scene: MapScene,
    actor_fid: str,
    prev_sp,
    init_viol_keys: set,
) -> Tuple[int, list]:
    b = scene.get_building(actor_fid)
    if b is not None:
        viols = check_building_topology(scene, b, prev_surface_pt=prev_sp)
        return len(viols), [v.key for v in viols if v.key not in init_viol_keys]
    lb = scene.get_label(actor_fid)
    if lb is not None:
        viols = check_label_topology(scene, lb)
        return len(viols), [v.key for v in viols if v.key not in init_viol_keys]
    return 0, []


def run_v21_constrained_deepseek(
    scene_in: MapScene,
    tile_id: str = "",
    max_rounds: int = 6,
    run_idx: int = 0,
    temperature: float = 0.2,
    allow_demote: bool = False,
    audit_log_path: Optional[str] = None,
) -> LLMRunSummary:
    """Scheme C Verifier + S5 Dependent LLM Selector: 0% exemption set-diff topology & energy gating."""
    if audit_log_path:
        raise ValueError("API logging disabled in this build")
    api_key = _load_deepseek_key()
    scene = scene_in.clone()
    base_comps = count_road_components(scene)
    init_gt = compute_independent_ground_truth(scene)

    init_topo = check_all_topology(scene, baseline_road_comps=base_comps, ignore_initial_b_fids=None)
    init_viol_keys = {v.key for v in init_topo.violations}

    inc_engine = IncrementalConflictEngine(scene, k_slots=8)
    cur_buf = inc_engine.to_buffer_metrics()
    cur_topo = init_topo
    cur_energy = compute_scene_energy(scene, cur_buf, cur_topo, 0)
    tabu = RealTabuList(tenure=4)

    api_calls = 0
    total_tokens = 0
    api_errors = 0
    echoed_model = ""
    latencies: List[float] = []
    rej_schema_oob = 0
    rej_apply = 0
    rej_topo = 0
    rej_energy = 0
    merged = 0
    tabu_notes: List[str] = []
    skipped_pairs: set = set()

    sys_p = (
        "You are a constrained cartographic planner. Pick the best candidate action_id from 'candidates' "
        "to resolve the collision pair while preserving semantics and avoiding tabu notes. "
        "Return JSON: {'action_id': int}."
    )

    for it in range(1, max_rounds + 1):
        tabu.purge_expired(it)
        if not cur_buf.conflict_pairs:
            break

        cp = None
        candidates: List[Dict[str, object]] = []
        for cand_cp in cur_buf.conflict_pairs:
            pk = (cand_cp.fid_a, cand_cp.fid_b)
            if pk in skipped_pairs:
                continue
            tmp_cands: List[Dict[str, object]] = []
            for fid in (cand_cp.fid_a, cand_cp.fid_b):
                ctx = compute_feasible_corridor(scene, fid)
                if ctx is None:
                    continue
                if ctx.feature_type == "label":
                    for sl in ctx.label_slots[:8]:
                        if sl.hits_barrier:
                            continue
                        sig = f"slot:{sl.offset[0]},{sl.offset[1]}"
                        blk, _ = tabu.is_tabu(fid, sig, it)
                        if not blk:
                            tmp_cands.append(
                                {
                                    "action_id": len(tmp_cands),
                                    "op": "move_label",
                                    "fid": fid,
                                    "offset": sl.offset,
                                    "leader_line": sl.leader_line,
                                    "sig": sig,
                                }
                            )
                    if allow_demote and ctx.can_demote:
                        tmp_cands.append({"action_id": len(tmp_cands), "op": "demote_label", "fid": fid, "sig": "demote"})
                elif ctx.feature_type == "building":
                    for peer in ctx.amalgamate_candidates[:2]:
                        sig = f"merge:{peer}"
                        blk, _ = tabu.is_tabu(fid, sig, it)
                        if not blk:
                            tmp_cands.append(
                                {
                                    "action_id": len(tmp_cands),
                                    "op": "amalgamate_buildings",
                                    "fid_a": fid,
                                    "fid_b": peer,
                                    "sig": sig,
                                }
                            )
                    for sd in ctx.safe_directions[:4]:
                        step = min(10.0, sd.max_step_px)
                        sig = f"shift:{int(sd.angle_deg)}:{int(step)}"
                        blk, _ = tabu.is_tabu(fid, sig, it)
                        if not blk:
                            tmp_cands.append(
                                {
                                    "action_id": len(tmp_cands),
                                    "op": "shift_building",
                                    "fid": fid,
                                    "dx": round(sd.dx * step, 2),
                                    "dy": round(sd.dy * step, 2),
                                    "sig": sig,
                                }
                            )
            if tmp_cands:
                cp = cand_cp
                candidates = tmp_cands[:10]
                break
            else:
                skipped_pairs.add(pk)

        if cp is None or not candidates:
            break

        user_p = json.dumps(
            {
                "conflict": {"fid_a": cp.fid_a, "fid_b": cp.fid_b, "type": cp.pair_type, "overlap_px": cp.overlap_pixels},
                "tabu_notes": tabu_notes[-4:],
                "candidates": candidates,
            },
            ensure_ascii=False,
        )
        try:
            resp, usage, lat, meta = _call_deepseek_json(api_key, sys_p, user_p, temperature=temperature)
            api_calls += 1
            echoed_model = meta.get("model", echoed_model)
            total_tokens += int(usage.get("total_tokens", 0))
            latencies.append(lat)
        except Exception as exc:
            api_errors += 1
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "SchemeC_Verifier+LLM_Selector",
                    "run_idx": run_idx,
                    "round_idx": it,
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "decision": {"status": "api_error", "error_type": type(exc).__name__},
                },
            )
            break

        raw_aid = resp.get("action_id")
        if isinstance(raw_aid, bool) or not isinstance(raw_aid, int) or not (0 <= raw_aid < len(candidates)):
            rej_schema_oob += 1
            tabu_notes.append(f"Rejected invalid/oob action_id={raw_aid!r} (valid 0..{len(candidates)-1})")
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "SchemeC_Verifier+LLM_Selector",
                    "run_idx": run_idx,
                    "round_idx": it,
                    "request_id": meta["request_id"],
                    "model": meta["model"],
                    "timestamp_utc": meta["timestamp_utc"],
                    "latency_ms": lat,
                    "usage": usage,
                    "system_prompt": sys_p,
                    "user_prompt": user_p,
                    "raw_content": meta["raw_content"],
                    "decision": {"status": "rejected_schema_oob", "raw_action_id": raw_aid},
                },
            )
            continue

        act = candidates[raw_aid]
        actor_fid = str(act.get("fid") or act.get("fid_a") or cp.fid_a)
        peer_fid = str(act["fid_b"]) if act["op"] == "amalgamate_buildings" else None
        prev_sp = None
        if act["op"] == "shift_building":
            b_old = scene.get_building(actor_fid)
            if b_old is not None:
                prev_sp = b_old.surface_point

        prev_v, _ = _local_new_viol_keys(scene, actor_fid, None, init_viol_keys)
        undo = apply_action_with_undo(scene, act)
        if undo is None:
            rej_apply += 1
            tabu.add(actor_fid, str(act["sig"]), it)
            tabu_notes.append(f"Rejected apply_fail {act['op']} on {actor_fid}")
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "SchemeC_Verifier+LLM_Selector",
                    "run_idx": run_idx,
                    "round_idx": it,
                    "request_id": meta["request_id"],
                    "model": meta["model"],
                    "timestamp_utc": meta["timestamp_utc"],
                    "latency_ms": lat,
                    "usage": usage,
                    "system_prompt": sys_p,
                    "user_prompt": user_p,
                    "raw_content": meta["raw_content"],
                    "decision": {"status": "rejected_apply_fail", "op": act["op"], "actor": actor_fid},
                },
            )
            continue

        changed = [actor_fid] + ([peer_fid] if peer_fid else [])
        inc_delta = inc_engine.apply_and_update(scene, changed)
        cand_buf = inc_engine.to_buffer_metrics()
        new_v, new_keys = _local_new_viol_keys(scene, actor_fid, prev_sp, init_viol_keys)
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
        cand_energy = compute_scene_energy(scene, cand_buf, cand_topo, 0)

        topo_worse = len(new_keys) > 0
        energy_worse = cand_energy >= cur_energy - 0.5
        if topo_worse or energy_worse:
            scene.rollback_undo(undo)
            inc_engine.rollback(inc_delta)
            reason = "rejected_topo" if topo_worse else "rejected_energy"
            if topo_worse:
                rej_topo += 1
            else:
                rej_energy += 1
            tabu.add(actor_fid, str(act["sig"]), it)
            tabu_notes.append(f"{reason} {act['op']} on {actor_fid}: E {cur_energy}->{cand_energy}, new_topo={len(new_keys)}")
            _append_audit_log(
                audit_log_path,
                {
                    "tile_id": tile_id,
                    "scene_name": scene.name,
                    "mode": "SchemeC_Verifier+LLM_Selector",
                    "run_idx": run_idx,
                    "round_idx": it,
                    "request_id": meta["request_id"],
                    "model": meta["model"],
                    "timestamp_utc": meta["timestamp_utc"],
                    "latency_ms": lat,
                    "usage": usage,
                    "system_prompt": sys_p,
                    "user_prompt": user_p,
                    "raw_content": meta["raw_content"],
                    "decision": {"status": reason, "op": act["op"], "actor": actor_fid, "energy": [cur_energy, cand_energy]},
                },
            )
            continue

        if act["op"] == "amalgamate_buildings":
            merged += 1
        cur_buf = cand_buf
        cur_topo = cand_topo
        cur_energy = cand_energy
        skipped_pairs = {p for p in skipped_pairs if actor_fid not in p}
        _append_audit_log(
            audit_log_path,
            {
                "tile_id": tile_id,
                "scene_name": scene.name,
                "mode": "SchemeC_Verifier+LLM_Selector",
                "run_idx": run_idx,
                "round_idx": it,
                "request_id": meta["request_id"],
                "model": meta["model"],
                "timestamp_utc": meta["timestamp_utc"],
                "latency_ms": lat,
                "usage": usage,
                "system_prompt": sys_p,
                "user_prompt": user_p,
                "raw_content": meta["raw_content"],
                "decision": {"status": "accepted", "op": act["op"], "actor": actor_fid, "energy": cand_energy},
            },
        )

    fin_gt = compute_independent_ground_truth(scene)
    fin_topo = check_all_topology(scene, baseline_road_comps=base_comps, ignore_initial_b_fids=None)
    fin_viol_keys = {v.key for v in fin_topo.violations}
    new_topo = len(fin_viol_keys - init_viol_keys)
    red = (init_gt.total_gt_overlap_px - fin_gt.total_gt_overlap_px) / max(1.0, init_gt.total_gt_overlap_px) * 100.0
    u_red = (init_gt.union_gt_overlap_px - fin_gt.union_gt_overlap_px) / max(1.0, init_gt.union_gt_overlap_px) * 100.0
    tot_l = len(scene.labels)
    dropped_l = sum(1 for l in scene.labels if l.dropped)
    total_rej = rej_schema_oob + rej_apply + rej_topo + rej_energy
    return LLMRunSummary(
        tile_id=tile_id,
        scene_name=scene.name,
        has_water=bool(scene.waters),
        mode="SchemeC_Verifier+LLM_Selector",
        run_idx=run_idx,
        api_calls=api_calls,
        total_tokens=total_tokens,
        mean_latency_ms=round(sum(latencies) / max(1, len(latencies)), 1),
        rejected_proposals=total_rej,
        rejected_schema_oob=rej_schema_oob,
        rejected_apply_fail=rej_apply,
        rejected_topo=rej_topo,
        rejected_energy=rej_energy,
        api_errors=api_errors,
        initial_gt_overlap_px=init_gt.total_gt_overlap_px,
        final_gt_overlap_px=fin_gt.total_gt_overlap_px,
        gt_reduction_pct=round(red, 2),
        init_union_px=init_gt.union_gt_overlap_px,
        final_union_px=fin_gt.union_gt_overlap_px,
        union_reduction_pct=round(u_red, 2),
        init_topo_raw=init_topo.total_violations,
        init_topo_clean=init_topo.total_violations,
        final_topo_clean=fin_topo.total_violations,
        new_topo_violations=new_topo,
        dropped_labels=dropped_l,
        label_retention_pct=round((tot_l - dropped_l) / max(1, tot_l) * 100.0, 2),
        merged_buildings=merged,
        echoed_model=echoed_model,
    )
