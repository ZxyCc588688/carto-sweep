"""Independent 2x supersampled raster intersection ground truth evaluator (strictly decoupled from multislot_buffer)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

from geom_kernel import BBox, SpatialGrid, bbox_overlap, poly_bbox
from models import MapScene

if TYPE_CHECKING:
    from multislot_buffer import BufferMetrics

GT_LAYER_WATER = 1
GT_LAYER_ROAD = 2
GT_LAYER_BUILDING = 3
GT_LAYER_LABEL = 4


def _gt_norm_pair(la: int, lb: int) -> Tuple[int, int]:
    return (la, lb) if la <= lb else (lb, la)


def _gt_is_legal_intersection(scene: MapScene, fid_a: str, la: int, fid_b: str, lb: int) -> bool:
    """Independent legality predicate: road-road and bridged/tunnel/layered road-water crossings are legal."""
    pair = _gt_norm_pair(la, lb)
    if pair == (GT_LAYER_ROAD, GT_LAYER_ROAD):
        return True
    if pair == (GT_LAYER_WATER, GT_LAYER_ROAD):
        rd_fid = fid_a if la == GT_LAYER_ROAD else fid_b
        rd = scene.get_road(rd_fid)
        if rd is not None and (rd.is_bridge or rd.is_tunnel or rd.layer != 0):
            return True
        return False
    return False


@dataclass
class GroundTruthSummary:
    """Independent geometric ground truth for a MapScene."""

    gt_pairs: Set[Tuple[str, str]]
    gt_area_px: Dict[Tuple[str, str], float]
    total_gt_overlap_px: float
    fully_occluded_fids: Set[str]
    pair_types: Dict[Tuple[str, str], str] = field(default_factory=dict)
    union_gt_overlap_px: float = 0.0


@dataclass
class BufferEvalResult:
    """Objective evaluation of a BufferMetrics output against independent GroundTruthSummary."""

    mode_name: str
    render_passes: int
    elapsed_ms: float
    peak_mem_kb: float
    pair_precision: float
    pair_recall: float
    pair_f1: float
    area_iou: float
    area_mae_pct: float
    full_occlusion_recall: float
    overflow_events: int
    gt_pair_count: int
    pred_pair_count: int


def _rasterize_2x_local(
    w: int,
    h: int,
    bb_f: BBox,
    draw_fn,
    scale: int = 2,
) -> Optional[Tuple[Tuple[int, int, int, int], np.ndarray]]:
    x0 = max(0, int(bb_f[0]) - 2)
    y0 = max(0, int(bb_f[1]) - 2)
    x1 = min(w, int(bb_f[2]) + 3)
    y1 = min(h, int(bb_f[3]) + 3)
    if x1 <= x0 or y1 <= y0:
        return None
    cw = (x1 - x0) * scale
    ch = (y1 - y0) * scale
    img = Image.new("L", (cw, ch), 0)
    dr = ImageDraw.Draw(img)
    draw_fn(dr, x0, y0, scale)
    arr = np.frombuffer(img.tobytes(), dtype=np.uint8).reshape((ch, cw)) > 0
    if not np.any(arr):
        return None
    return (x0 * scale, y0 * scale, x1 * scale, y1 * scale), arr


def compute_independent_ground_truth(scene: MapScene, min_overlap_px: float = 1.0) -> GroundTruthSummary:
    """Compute true geometric pairwise overlap areas via 2x supersampled independent vector intersection."""
    scale = 2
    inv_s2 = 1.0 / (scale * scale)
    w, h = scene.width, scene.height

    geoms: List[Tuple[str, int, BBox, Tuple[int, int, int, int], np.ndarray]] = []
    grid = SpatialGrid(cell_size=48.0)

    def add_geom(fid: str, layer: int, bb_f: BBox, draw_fn) -> None:
        res = _rasterize_2x_local(w, h, bb_f, draw_fn, scale=scale)
        if res is None:
            return
        sbox, mask = res
        geoms.append((fid, layer, bb_f, sbox, mask))
        grid.insert(str(len(geoms) - 1), bb_f)

    for wt in scene.waters:
        if wt.kind == "polygon":
            bb = poly_bbox(wt.geom)
            def _dw(dr, ox, oy, sc, g=wt.geom, hs=wt.holes):
                dr.polygon([((p[0] - ox) * sc, (p[1] - oy) * sc) for p in g], fill=255)
                for h_ring in hs:
                    dr.polygon([((p[0] - ox) * sc, (p[1] - oy) * sc) for p in h_ring], fill=0)
            add_geom(wt.fid, GT_LAYER_WATER, bb, _dw)
        else:
            pad = wt.width * 0.5 + 2.0
            bb = poly_bbox(wt.geom)
            bb_p = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
            add_geom(
                wt.fid,
                GT_LAYER_WATER,
                bb_p,
                lambda dr, ox, oy, sc, g=wt.geom, wd=wt.width: dr.line(
                    [((p[0] - ox) * sc, (p[1] - oy) * sc) for p in g], fill=255, width=max(2, int(round(wd * sc))), joint="curve"
                ),
            )

    for rd in scene.roads:
        pad = rd.width * 0.5 + 2.0
        bb = poly_bbox(rd.pts)
        bb_p = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
        add_geom(
            rd.fid,
            GT_LAYER_ROAD,
            bb_p,
            lambda dr, ox, oy, sc, g=rd.pts, wd=rd.width: dr.line(
                [((p[0] - ox) * sc, (p[1] - oy) * sc) for p in g], fill=255, width=max(2, int(round(wd * sc))), joint="curve"
            ),
        )

    for b in scene.buildings:
        if b.dropped or len(b.poly) < 3:
            continue
        def _db(dr, ox, oy, sc, g=b.poly, hs=b.holes):
            dr.polygon([((p[0] - ox) * sc, (p[1] - oy) * sc) for p in g], fill=255)
            for h_ring in hs:
                dr.polygon([((p[0] - ox) * sc, (p[1] - oy) * sc) for p in h_ring], fill=0)
        add_geom(b.fid, GT_LAYER_BUILDING, b.bbox, _db)

    for lb in scene.labels:
        if lb.dropped:
            continue
        bb = lb.bbox
        add_geom(
            lb.fid,
            GT_LAYER_LABEL,
            bb,
            lambda dr, ox, oy, sc, box=bb: dr.rectangle(
                ((box[0] - ox) * sc, (box[1] - oy) * sc, (box[2] - ox) * sc, (box[3] - oy) * sc), fill=255
            ),
        )

    gt_pairs: Set[Tuple[str, str]] = set()
    gt_area_px: Dict[Tuple[str, str], float] = {}
    pair_types: Dict[Tuple[str, str], str] = {}
    covered_masks: Dict[int, np.ndarray] = {}
    union_canvas = np.zeros((h * scale, w * scale), dtype=np.uint8)

    for idx_a, (fa, la, bba, sba, ma) in enumerate(geoms):
        cand_indices = grid.query(bba, margin=1.0)
        for c_str in cand_indices:
            idx_b = int(c_str)
            if idx_b <= idx_a:
                continue
            fb, lb, bbb, sbb, mb = geoms[idx_b]
            if not bbox_overlap(bba, bbb, margin=1.0):
                continue
            ix0 = max(sba[0], sbb[0])
            iy0 = max(sba[1], sbb[1])
            ix1 = min(sba[2], sbb[2])
            iy1 = min(sba[3], sbb[3])
            if ix1 <= ix0 or iy1 <= iy0:
                continue
            sub_a = ma[iy0 - sba[1] : iy1 - sba[1], ix0 - sba[0] : ix1 - sba[0]]
            sub_b = mb[iy0 - sbb[1] : iy1 - sbb[1], ix0 - sbb[0] : ix1 - sbb[0]]
            inter = sub_a & sub_b
            cnt = int(np.count_nonzero(inter))
            if cnt <= 0:
                continue
            area_px = cnt * inv_s2

            # Track occlusion by higher Z-order layers (idx_b > idx_a since geoms appended in Z-order)
            if lb >= la:
                cm = covered_masks.get(idx_a)
                if cm is None:
                    cm = np.zeros_like(ma)
                    covered_masks[idx_a] = cm
                cm[iy0 - sba[1] : iy1 - sba[1], ix0 - sba[0] : ix1 - sba[0]] |= inter

            if _gt_is_legal_intersection(scene, fa, la, fb, lb):
                continue
            if area_px < min_overlap_px:
                continue
            union_canvas[iy0:iy1, ix0:ix1] |= inter
            key = (fa, fb) if fa <= fb else (fb, fa)
            gt_pairs.add(key)
            gt_area_px[key] = round(area_px, 2)
            pair_types[key] = f"{la}-{lb}"

    fully_occluded: Set[str] = set()
    for idx_a, cm in covered_masks.items():
        fa, la, _, _, ma = geoms[idx_a]
        if la in (GT_LAYER_BUILDING, GT_LAYER_LABEL):
            tot = int(np.count_nonzero(ma))
            cov = int(np.count_nonzero(cm))
            if tot > 0 and cov >= 0.90 * tot:
                fully_occluded.add(fa)

    # Pair-sum and true union overlap area in 1x pixels
    total_gt_area = round(sum(gt_area_px.values()), 2)
    union_gt_area = round(int(np.count_nonzero(union_canvas)) * inv_s2, 2)
    return GroundTruthSummary(
        gt_pairs=gt_pairs,
        gt_area_px=gt_area_px,
        total_gt_overlap_px=total_gt_area,
        fully_occluded_fids=fully_occluded,
        pair_types=pair_types,
        union_gt_overlap_px=union_gt_area,
    )


def evaluate_buffer_against_gt(bm: BufferMetrics, gt: GroundTruthSummary) -> BufferEvalResult:
    """Compare any buffer method's output strictly against independent GroundTruthSummary."""
    pred_pairs = {(cp.fid_a, cp.fid_b) if cp.fid_a <= cp.fid_b else (cp.fid_b, cp.fid_a) for cp in bm.conflict_pairs}
    tp = len(gt.gt_pairs & pred_pairs)
    fp = len(pred_pairs - gt.gt_pairs)
    fn = len(gt.gt_pairs - pred_pairs)
    prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if not gt.gt_pairs else 0.0)
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # Area IoU / MAE across union of pairs
    if not bm.area_measurable:
        area_iou = 0.0
        area_mae_pct = 100.0
    else:
        all_keys = gt.gt_pairs | pred_pairs
        inter_sum = 0.0
        union_sum = 0.0
        abs_err = 0.0
        gt_sum = 0.0
        for k in all_keys:
            ga = gt.gt_area_px.get(k, 0.0)
            pa = float(bm.pair_overlap_map.get(k, 0))
            inter_sum += min(ga, pa)
            union_sum += max(ga, pa)
            abs_err += abs(ga - pa)
            gt_sum += ga
        area_iou = (inter_sum / union_sum) if union_sum > 0 else 1.0
        area_mae_pct = (abs_err / gt_sum * 100.0) if gt_sum > 0 else 0.0

    # Full occlusion recall: fraction of fully occluded features appearing in >= 1 predicted conflict pair
    if gt.fully_occluded_fids:
        detected_fids = {fid for a, b in pred_pairs for fid in (a, b)}
        occ_rec = len(gt.fully_occluded_fids & detected_fids) / len(gt.fully_occluded_fids)
    else:
        occ_rec = 1.0

    return BufferEvalResult(
        mode_name=bm.mode_name,
        render_passes=bm.render_passes,
        elapsed_ms=bm.elapsed_ms,
        peak_mem_kb=bm.peak_mem_kb,
        pair_precision=round(prec, 4),
        pair_recall=round(rec, 4),
        pair_f1=round(f1, 4),
        area_iou=round(area_iou, 4),
        area_mae_pct=round(area_mae_pct, 2),
        full_occlusion_recall=round(occ_rec, 4),
        overflow_events=bm.overflow_events,
        gt_pair_count=len(gt.gt_pairs),
        pred_pair_count=len(pred_pairs),
    )
