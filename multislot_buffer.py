"""Tile-based NumPy vectorized Multi-Slot Conflict ID Buffer + fair Single-Slot/Multi-Pass baselines."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from PIL import Image, ImageDraw

from geom_kernel import BBox, bbox_overlap, dist_pt_seg, poly_bbox
from models import MapScene, Point
from osm_loader import load_cjk_font

LAYER_WATER = 1
LAYER_ROAD = 2
LAYER_BUILDING = 3
LAYER_LABEL = 4


def norm_layer_pair(la: int, lb: int) -> Tuple[int, int]:
    """Always sort layer pair (min, max) to prevent asymmetric lookup bugs."""
    return (la, lb) if la <= lb else (lb, la)


# Fixed F-03: All keys strictly stored in sorted (min_layer, max_layer) order!
PAIR_WEIGHTS: Dict[Tuple[int, int], float] = {
    norm_layer_pair(LAYER_WATER, LAYER_WATER): 1.5,
    norm_layer_pair(LAYER_WATER, LAYER_ROAD): 3.0,
    norm_layer_pair(LAYER_WATER, LAYER_BUILDING): 4.5,
    norm_layer_pair(LAYER_WATER, LAYER_LABEL): 2.8,
    norm_layer_pair(LAYER_ROAD, LAYER_ROAD): 1.5,
    norm_layer_pair(LAYER_ROAD, LAYER_BUILDING): 4.0,
    norm_layer_pair(LAYER_ROAD, LAYER_LABEL): 2.6,
    norm_layer_pair(LAYER_BUILDING, LAYER_BUILDING): 3.5,
    norm_layer_pair(LAYER_BUILDING, LAYER_LABEL): 2.2,
    norm_layer_pair(LAYER_LABEL, LAYER_LABEL): 3.2,
}


def pair_weight(la: int, lb: int) -> float:
    """Return exact conflict severity weight for any ordered or unordered layer pair."""
    return PAIR_WEIGHTS[norm_layer_pair(la, lb)]


def layer_name(layer: int) -> str:
    return {
        LAYER_WATER: "water",
        LAYER_ROAD: "road",
        LAYER_BUILDING: "building",
        LAYER_LABEL: "label",
    }.get(layer, "unknown")


@dataclass
class ConflictPair:
    """Exact collision pair recorded by buffer rasterization."""

    fid_a: str
    fid_b: str
    layer_a: int
    layer_b: int
    pair_type: str
    overlap_pixels: int
    weighted_score: float
    centroid: Point
    roi_bbox: Tuple[int, int, int, int]


@dataclass
class BufferMetrics:
    """Performance and detection output of a buffer pass configuration."""

    mode_name: str
    render_passes: int
    elapsed_ms: float
    peak_mem_kb: float
    total_conflict_pixels: int
    weighted_conflict_pixels: float
    overflow_pixels: int
    overflow_events: int
    area_measurable: bool
    conflict_pairs: List[ConflictPair] = field(default_factory=list)
    pair_overlap_map: Dict[Tuple[str, str], int] = field(default_factory=dict)
    boundary_pairs_only: List[Tuple[str, str]] = field(default_factory=list)


@dataclass
class _RasterItem:
    idx: int
    fid: str
    layer: int
    priority: int
    bbox: Tuple[int, int, int, int]  # (x0, y0, x1, y1)
    packed_mask: np.ndarray  # bit-packed uint8 (ch, ceil(cw/8))
    shape: Tuple[int, int]  # (ch, cw)

    @property
    def nbytes(self) -> int:
        return int(self.packed_mask.nbytes)

    def unpack(self) -> np.ndarray:
        ch, cw = self.shape
        if ch <= 0 or cw <= 0:
            return np.zeros((0, 0), dtype=bool)
        unpacked = np.unpackbits(self.packed_mask, axis=1, count=cw)
        return unpacked.view(bool)


def _pack_bool_mask(arr: np.ndarray) -> np.ndarray:
    return np.packbits(arr.astype(np.uint8, copy=False), axis=1)


def _rasterize_single_feature(
    idx: int,
    fid: str,
    layer: int,
    pri: int,
    w: int,
    h: int,
    bb_f: BBox,
    draw_fn,
) -> Optional[_RasterItem]:
    x0 = max(0, int(bb_f[0]) - 2)
    y0 = max(0, int(bb_f[1]) - 2)
    x1 = min(w, int(bb_f[2]) + 3)
    y1 = min(h, int(bb_f[3]) + 3)
    if x1 <= x0 or y1 <= y0:
        return None
    cw, ch = x1 - x0, y1 - y0
    mimg = Image.new("L", (cw, ch), 0)
    dr = ImageDraw.Draw(mimg)
    draw_fn(dr, x0, y0)
    arr = np.frombuffer(mimg.tobytes(), dtype=np.uint8).reshape((ch, cw)) > 0
    if not np.any(arr):
        return None
    return _RasterItem(
        idx=idx,
        fid=fid,
        layer=layer,
        priority=pri,
        bbox=(x0, y0, x1, y1),
        packed_mask=_pack_bool_mask(arr),
        shape=(ch, cw),
    )


def _rasterize_feature_obj(scene: MapScene, fid: str, idx: int) -> Optional[_RasterItem]:
    w, h = scene.width, scene.height
    b = scene.get_building(fid)
    if b is not None:
        if b.dropped or len(b.poly) < 3:
            return None
        bb = b.bbox
        def _draw_bp(dr, ox, oy, g=b.poly, hs=b.holes):
            dr.polygon([(p[0] - ox, p[1] - oy) for p in g], fill=255)
            for h_ring in hs:
                dr.polygon([(p[0] - ox, p[1] - oy) for p in h_ring], fill=0)
        return _rasterize_single_feature(idx, b.fid, LAYER_BUILDING, b.priority, w, h, bb, _draw_bp)
    lb = scene.get_label(fid)
    if lb is not None:
        if lb.dropped:
            return None
        bb = lb.bbox
        return _rasterize_single_feature(
            idx,
            lb.fid,
            LAYER_LABEL,
            lb.priority,
            w,
            h,
            bb,
            lambda dr, ox, oy, box=bb: dr.rectangle(
                (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy), fill=255
            ),
        )
    return None


def _rasterize_items(scene: MapScene) -> Tuple[List[_RasterItem], Dict[int, Tuple[str, int, int]]]:
    """Rasterize each active feature into its tight bit-packed local mask once."""
    w, h = scene.width, scene.height
    items: List[_RasterItem] = []
    idx_to_meta: Dict[int, Tuple[str, int, int]] = {}
    next_idx = 1

    def add_item(fid: str, layer: int, pri: int, bb_f: BBox, draw_fn) -> None:
        nonlocal next_idx
        it = _rasterize_single_feature(next_idx, fid, layer, pri, w, h, bb_f, draw_fn)
        if it is None:
            return
        idx_to_meta[next_idx] = (fid, layer, pri)
        items.append(it)
        next_idx += 1

    for wt in scene.waters:
        if wt.kind == "polygon":
            bb = poly_bbox(wt.geom)
            def _draw_wp(dr, ox, oy, g=wt.geom, hs=wt.holes):
                dr.polygon([(p[0] - ox, p[1] - oy) for p in g], fill=255)
                for h_ring in hs:
                    dr.polygon([(p[0] - ox, p[1] - oy) for p in h_ring], fill=0)
            add_item(wt.fid, LAYER_WATER, wt.priority, bb, _draw_wp)
        else:
            pad = wt.width * 0.5 + 2.0
            bb = poly_bbox(wt.geom)
            bb_p = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
            add_item(
                wt.fid,
                LAYER_WATER,
                wt.priority,
                bb_p,
                lambda dr, ox, oy, g=wt.geom, wd=int(wt.width): dr.line(
                    [(p[0] - ox, p[1] - oy) for p in g], fill=255, width=max(2, wd), joint="curve"
                ),
            )

    for rd in scene.roads:
        pad = rd.width * 0.5 + 2.0
        bb = poly_bbox(rd.pts)
        bb_p = (bb[0] - pad, bb[1] - pad, bb[2] + pad, bb[3] + pad)
        add_item(
            rd.fid,
            LAYER_ROAD,
            rd.priority,
            bb_p,
            lambda dr, ox, oy, g=rd.pts, wd=int(rd.width): dr.line(
                [(p[0] - ox, p[1] - oy) for p in g], fill=255, width=max(2, wd), joint="curve"
            ),
        )

    for b in scene.buildings:
        if b.dropped or len(b.poly) < 3:
            continue
        bb = b.bbox
        def _draw_bp(dr, ox, oy, g=b.poly, hs=b.holes):
            dr.polygon([(p[0] - ox, p[1] - oy) for p in g], fill=255)
            for h_ring in hs:
                dr.polygon([(p[0] - ox, p[1] - oy) for p in h_ring], fill=0)
        add_item(b.fid, LAYER_BUILDING, b.priority, bb, _draw_bp)

    for lb in scene.labels:
        if lb.dropped:
            continue
        bb = lb.bbox
        add_item(
            lb.fid,
            LAYER_LABEL,
            lb.priority,
            bb,
            lambda dr, ox, oy, box=bb: dr.rectangle(
                (box[0] - ox, box[1] - oy, box[2] - ox, box[3] - oy), fill=255
            ),
        )

    return items, idx_to_meta


def is_legal_intersection(scene: MapScene, fid_a: str, la: int, fid_b: str, lb: int) -> bool:
    """Bridge/tunnel/layered roads are legal over water or other roads; unbridged crossings are NOT."""
    pair = norm_layer_pair(la, lb)
    if pair == (LAYER_ROAD, LAYER_ROAD):
        return True
    if pair == (LAYER_WATER, LAYER_ROAD):
        rd_fid = fid_a if la == LAYER_ROAD else fid_b
        rd = scene.get_road(rd_fid)
        if rd is not None and (rd.is_bridge or rd.is_tunnel or rd.layer != 0):
            return True
        return False
    return False


def _build_pair_list(
    scene: MapScene,
    pair_counts: Dict[Tuple[int, int], int],
    pair_sums: Dict[Tuple[int, int], Tuple[float, float]],
    pair_boxes: Dict[Tuple[int, int], List[int]],
    idx_to_meta: Dict[int, Tuple[str, int, int]],
    min_pixels: int = 1,
) -> Tuple[List[ConflictPair], Dict[Tuple[str, str], int]]:
    pairs: List[ConflictPair] = []
    ov_map: Dict[Tuple[str, str], int] = {}
    for (ia, ib), cnt in pair_counts.items():
        if cnt < min_pixels:
            continue
        fa, la, pa = idx_to_meta[ia]
        fb, lb, pb = idx_to_meta[ib]
        if is_legal_intersection(scene, fa, la, fb, lb):
            continue
        pw = pair_weight(la, lb)
        wscore = cnt * pw * (0.5 + 0.005 * (pa + pb))
        sx, sy = pair_sums.get((ia, ib), (0.0, 0.0))
        bx = pair_boxes.get((ia, ib), [0, 0, 1, 1])
        key = (fa, fb) if fa <= fb else (fb, fa)
        ov_map[key] = cnt
        pairs.append(
            ConflictPair(
                fid_a=key[0],
                fid_b=key[1],
                layer_a=la if key[0] == fa else lb,
                layer_b=lb if key[1] == fb else la,
                pair_type=f"{layer_name(la)}-{layer_name(lb)}",
                overlap_pixels=cnt,
                weighted_score=round(wscore, 2),
                centroid=(sx / cnt, sy / cnt),
                roi_bbox=(bx[0], bx[1], bx[2], bx[3]),
            )
        )
    pairs.sort(key=lambda c: -c.weighted_score)
    return pairs, ov_map


def _process_tile_multislot(
    scene: MapScene,
    tile_items: List[_RasterItem],
    tx0: int,
    ty0: int,
    tx1: int,
    ty1: int,
    tile_slots: np.ndarray,
    tile_counts: np.ndarray,
    k_slots: int,
    idx_to_meta: Dict[int, Tuple[str, int, int]],
    unpacked_cache: Dict[int, np.ndarray],
    pair_counts: Optional[Dict[Tuple[int, int], int]] = None,
    pair_sums: Optional[Dict[Tuple[int, int], Tuple[float, float]]] = None,
    pair_boxes: Optional[Dict[Tuple[int, int], List[int]]] = None,
) -> Tuple[int, float, int, int]:
    """Process one sparse tile using reusable fixed-size slot/count buffers (zero full-frame allocation)."""
    tw, th = tx1 - tx0, ty1 - ty0
    sub_slots = tile_slots[:th, :tw, :]
    sub_cnt = tile_counts[:th, :tw]
    sub_cnt.fill(0)
    overflow_list: Dict[int, List[int]] = {}
    overflow_events = 0

    for it in tile_items:
        ix0 = max(tx0, it.bbox[0])
        iy0 = max(ty0, it.bbox[1])
        ix1 = min(tx1, it.bbox[2])
        iy1 = min(ty1, it.bbox[3])
        if ix1 <= ix0 or iy1 <= iy0:
            continue
        m_full = unpacked_cache.get(it.idx)
        if m_full is None:
            m_full = it.unpack()
            unpacked_cache[it.idx] = m_full
        m_sub = m_full[iy0 - it.bbox[1] : iy1 - it.bbox[1], ix0 - it.bbox[0] : ix1 - it.bbox[0]]
        if not np.any(m_sub):
            continue
        lx0, ly0 = ix0 - tx0, iy0 - ty0
        lx1, ly1 = ix1 - tx0, iy1 - ty0
        cnt_view = sub_cnt[ly0:ly1, lx0:lx1]
        slot_view = sub_slots[ly0:ly1, lx0:lx1, :]

        # Compute fit_mask and ov_mask from pre-update cnt_view so the K-th item is NEVER double-counted
        fit_mask = m_sub & (cnt_view < k_slots)
        ov_mask = m_sub & (cnt_view >= k_slots)

        if np.any(fit_mask):
            ys, xs = np.nonzero(fit_mask)
            s_idx = cnt_view[ys, xs]
            slot_view[ys, xs, s_idx] = it.idx
            cnt_view[ys, xs] = s_idx + 1

        if np.any(ov_mask):
            ys, xs = np.nonzero(ov_mask)
            for ry, rx in zip(ys.tolist(), xs.tolist()):
                lry, lrx = ly0 + ry, lx0 + rx
                pos = lry * tw + lrx
                overflow_list.setdefault(pos, []).append(it.idx)
                sub_cnt[lry, lrx] += 1
                overflow_events += 1

    coll_ys, coll_xs = np.nonzero(sub_cnt >= 2)
    tile_conflict_px = 0
    tile_weighted_px = 0.0

    for ry, rx in zip(coll_ys.tolist(), coll_xs.tolist()):
        c = int(sub_cnt[ry, rx])
        base_hits = sub_slots[ry, rx, : min(c, k_slots)].tolist()
        if c > k_slots:
            base_hits.extend(overflow_list.get(ry * tw + rx, []))

        px_max_w = 0.0
        has_illegal = False
        nh = len(base_hits)
        gx, gy = tx0 + rx, ty0 + ry
        for i in range(nh):
            ia = base_hits[i]
            fa, la, _ = idx_to_meta[ia]
            for j in range(i + 1, nh):
                ib = base_hits[j]
                if ia == ib:
                    continue
                fb, lb, _ = idx_to_meta[ib]
                if is_legal_intersection(scene, fa, la, fb, lb):
                    continue
                has_illegal = True
                pw = pair_weight(la, lb)
                if pw > px_max_w:
                    px_max_w = pw
                if pair_counts is not None and pair_sums is not None and pair_boxes is not None:
                    k = (ia, ib) if ia < ib else (ib, ia)
                    pair_counts[k] = pair_counts.get(k, 0) + 1
                    sx, sy = pair_sums.get(k, (0.0, 0.0))
                    pair_sums[k] = (sx + gx, sy + gy)
                    bx = pair_boxes.get(k)
                    if bx is None:
                        pair_boxes[k] = [gx, gy, gx, gy]
                    else:
                        if gx < bx[0]:
                            bx[0] = gx
                        if gy < bx[1]:
                            bx[1] = gy
                        if gx > bx[2]:
                            bx[2] = gx
                        if gy > bx[3]:
                            bx[3] = gy
        if has_illegal:
            tile_conflict_px += 1
            tile_weighted_px += px_max_w

    return tile_conflict_px, tile_weighted_px, len(overflow_list), overflow_events


def run_multislot_buffer(
    scene: MapScene,
    k_slots: int = 8,
    min_pair_pixels: int = 1,
    tile_size: int = 64,
) -> BufferMetrics:
    """Single-pass Tile-Streaming Multi-Slot Conflict ID Buffer with bit-packed masks and zero silent loss."""
    t0 = time.perf_counter()
    w, h = scene.width, scene.height
    items, idx_to_meta = _rasterize_items(scene)

    slot_dtype = np.uint16 if len(items) < 65535 else np.uint32
    tile_slots = np.zeros((tile_size, tile_size, k_slots), dtype=slot_dtype)
    tile_counts = np.zeros((tile_size, tile_size), dtype=np.uint16)

    nx = (w + tile_size - 1) // tile_size
    ny = (h + tile_size - 1) // tile_size
    buckets: List[List[_RasterItem]] = [[] for _ in range(nx * ny)]
    for it in items:
        tx_a = max(0, it.bbox[0] // tile_size)
        tx_b = min(nx - 1, (it.bbox[2] - 1) // tile_size)
        ty_a = max(0, it.bbox[1] // tile_size)
        ty_b = min(ny - 1, (it.bbox[3] - 1) // tile_size)
        for ty in range(ty_a, ty_b + 1):
            row_off = ty * nx
            for tx in range(tx_a, tx_b + 1):
                buckets[row_off + tx].append(it)

    pair_counts: Dict[Tuple[int, int], int] = {}
    pair_sums: Dict[Tuple[int, int], Tuple[float, float]] = {}
    pair_boxes: Dict[Tuple[int, int], List[int]] = {}
    total_conflict_pixels = 0
    weighted_conflict_pixels = 0.0
    overflow_pixels = 0
    overflow_events = 0
    unpacked_cache: Dict[int, np.ndarray] = {}

    for ty in range(ny):
        ty0 = ty * tile_size
        ty1 = min(h, ty0 + tile_size)
        for tx in range(nx):
            t_items = buckets[ty * nx + tx]
            if len(t_items) < 2:
                continue
            tx0 = tx * tile_size
            tx1 = min(w, tx0 + tile_size)
            c_px, w_px, ov_px, ov_ev = _process_tile_multislot(
                scene,
                t_items,
                tx0,
                ty0,
                tx1,
                ty1,
                tile_slots,
                tile_counts,
                k_slots,
                idx_to_meta,
                unpacked_cache,
                pair_counts=pair_counts,
                pair_sums=pair_sums,
                pair_boxes=pair_boxes,
            )
            total_conflict_pixels += c_px
            weighted_conflict_pixels += w_px
            overflow_pixels += ov_px
            overflow_events += ov_ev

    unpacked_cache.clear()
    pairs, ov_map = _build_pair_list(scene, pair_counts, pair_sums, pair_boxes, idx_to_meta, min_pixels=min_pair_pixels)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    packed_kb = sum(it.nbytes for it in items) / 1024.0
    mem_kb = (tile_slots.nbytes + tile_counts.nbytes) / 1024.0 + packed_kb + overflow_pixels * 0.064
    return BufferMetrics(
        mode_name=f"Multi-Slot (1-Pass, K={k_slots})",
        render_passes=1,
        elapsed_ms=round(elapsed_ms, 2),
        peak_mem_kb=round(mem_kb, 1),
        total_conflict_pixels=total_conflict_pixels,
        weighted_conflict_pixels=round(weighted_conflict_pixels, 2),
        overflow_pixels=overflow_pixels,
        overflow_events=overflow_events,
        area_measurable=True,
        conflict_pairs=pairs,
        pair_overlap_map=ov_map,
    )


def run_single_slot_1pass(scene: MapScene, min_boundary: int = 2) -> BufferMetrics:
    """Single-Slot 1-Pass ID Buffer with 4-neighbor boundary probing (fair uint16 baseline)."""
    t0 = time.perf_counter()
    w, h = scene.width, scene.height
    items, idx_to_meta = _rasterize_items(scene)

    buf_dtype = np.uint16 if len(items) < 65535 else np.uint32
    buf = np.zeros((h, w), dtype=buf_dtype)
    for it in items:
        x0, y0, x1, y1 = it.bbox
        sub = buf[y0:y1, x0:x1]
        sub[it.unpack()] = it.idx

    # 4-neighbor vectorized adjacency
    b_counts: Dict[Tuple[int, int], int] = {}
    h_diff = (buf[:, :-1] != buf[:, 1:]) & (buf[:, :-1] > 0) & (buf[:, 1:] > 0)
    ys, xs = np.nonzero(h_diff)
    for py, px in zip(ys.tolist(), xs.tolist()):
        a, b = int(buf[py, px]), int(buf[py, px + 1])
        k = (a, b) if a < b else (b, a)
        b_counts[k] = b_counts.get(k, 0) + 1

    v_diff = (buf[:-1, :] != buf[1:, :]) & (buf[:-1, :] > 0) & (buf[1:, :] > 0)
    ys, xs = np.nonzero(v_diff)
    for py, px in zip(ys.tolist(), xs.tolist()):
        a, b = int(buf[py, px]), int(buf[py + 1, px])
        k = (a, b) if a < b else (b, a)
        b_counts[k] = b_counts.get(k, 0) + 1

    boundary_pairs: List[Tuple[str, str]] = []
    ranked: List[Tuple[int, Tuple[str, str], int, int]] = []
    for (ia, ib), cnt in b_counts.items():
        if cnt < min_boundary:
            continue
        fa, la, _ = idx_to_meta[ia]
        fb, lb, _ = idx_to_meta[ib]
        if is_legal_intersection(scene, fa, la, fb, lb):
            continue
        key = (fa, fb) if fa <= fb else (fb, fa)
        ranked.append((cnt, key, la, lb))

    ranked.sort(key=lambda x: -x[0])
    pairs: List[ConflictPair] = []
    for cnt, key, la, lb in ranked:
        boundary_pairs.append(key)
        pairs.append(
            ConflictPair(
                fid_a=key[0],
                fid_b=key[1],
                layer_a=la,
                layer_b=lb,
                pair_type=f"{layer_name(la)}-{layer_name(lb)}",
                overlap_pixels=cnt,  # boundary proxy only
                weighted_score=float(cnt) * pair_weight(la, lb),
                centroid=(0.0, 0.0),
                roi_bbox=(0, 0, 1, 1),
            )
        )

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    packed_kb = sum(it.nbytes for it in items) / 1024.0
    mem_kb = buf.nbytes / 1024.0 + packed_kb
    return BufferMetrics(
        mode_name="Single-Slot (1-Pass Boundary)",
        render_passes=1,
        elapsed_ms=round(elapsed_ms, 2),
        peak_mem_kb=round(mem_kb, 1),
        total_conflict_pixels=len(boundary_pairs),
        weighted_conflict_pixels=sum(p.weighted_score for p in pairs),
        overflow_pixels=0,
        overflow_events=0,
        area_measurable=False,  # genuinely 1-pass cannot measure interior area
        conflict_pairs=pairs,
        pair_overlap_map={},
        boundary_pairs_only=boundary_pairs,
    )


def run_single_slot_depth_peeling(
    scene: MapScene,
    max_passes: int = 4,
    min_pair_pixels: int = 1,
) -> BufferMetrics:
    """Fair Single-Slot Depth-Peeling baseline (uint16 + bit-packed masks): renders up to P passes."""
    t0 = time.perf_counter()
    w, h = scene.width, scene.height
    items, idx_to_meta = _rasterize_items(scene)

    buf_dtype = np.uint16 if len(items) < 65535 else np.uint32
    peeled_layers: List[np.ndarray] = []
    prev_masks: List[np.ndarray] = []
    unpacked_cache: Dict[int, np.ndarray] = {it.idx: it.unpack() for it in items}

    for p in range(max_passes):
        pass_buf = np.zeros((h, w), dtype=buf_dtype)
        for it in items:
            x0, y0, x1, y1 = it.bbox
            m = unpacked_cache[it.idx]
            if p > 0:
                blocked = np.zeros_like(m)
                for pm in prev_masks:
                    blocked |= (pm[y0:y1, x0:x1] == it.idx)
                m = m & (~blocked)
            sub = pass_buf[y0:y1, x0:x1]
            sub[m] = it.idx
        if not np.any(pass_buf):
            break
        peeled_layers.append(pass_buf)
        prev_masks.append(pass_buf)
    unpacked_cache.clear()

    stacked = np.stack(peeled_layers, axis=-1) if peeled_layers else np.zeros((h, w, 1), dtype=buf_dtype)
    actual_passes = stacked.shape[2]
    hit_cnt = np.sum(stacked > 0, axis=-1)
    coll_ys, coll_xs = np.nonzero(hit_cnt >= 2)

    pair_counts: Dict[Tuple[int, int], int] = {}
    pair_sums: Dict[Tuple[int, int], Tuple[float, float]] = {}
    pair_boxes: Dict[Tuple[int, int], List[int]] = {}
    total_conflict_pixels = 0
    weighted_conflict_pixels = 0.0

    for py, px in zip(coll_ys.tolist(), coll_xs.tolist()):
        ids = [int(v) for v in stacked[py, px] if v > 0]
        px_max_w = 0.0
        has_illegal = False
        for i in range(len(ids)):
            ia = ids[i]
            fa, la, _ = idx_to_meta[ia]
            for j in range(i + 1, len(ids)):
                ib = ids[j]
                if ia == ib:
                    continue
                fb, lb, _ = idx_to_meta[ib]
                if is_legal_intersection(scene, fa, la, fb, lb):
                    continue
                has_illegal = True
                pw = pair_weight(la, lb)
                if pw > px_max_w:
                    px_max_w = pw
                k = (ia, ib) if ia < ib else (ib, ia)
                pair_counts[k] = pair_counts.get(k, 0) + 1
                sx, sy = pair_sums.get(k, (0.0, 0.0))
                pair_sums[k] = (sx + px, sy + py)
                bx = pair_boxes.get(k)
                if bx is None:
                    pair_boxes[k] = [px, py, px, py]
                else:
                    if px < bx[0]:
                        bx[0] = px
                    if py < bx[1]:
                        bx[1] = py
                    if px > bx[2]:
                        bx[2] = px
                    if py > bx[3]:
                        bx[3] = py
        if has_illegal:
            total_conflict_pixels += 1
            weighted_conflict_pixels += px_max_w

    pairs, ov_map = _build_pair_list(scene, pair_counts, pair_sums, pair_boxes, idx_to_meta, min_pixels=min_pair_pixels)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    packed_kb = sum(it.nbytes for it in items) / 1024.0
    mem_kb = stacked.nbytes / 1024.0 + packed_kb
    return BufferMetrics(
        mode_name=f"Single-Slot Depth-Peeling ({max_passes}-Pass)",
        render_passes=actual_passes,
        elapsed_ms=round(elapsed_ms, 2),
        peak_mem_kb=round(mem_kb, 1),
        total_conflict_pixels=total_conflict_pixels,
        weighted_conflict_pixels=round(weighted_conflict_pixels, 2),
        overflow_pixels=0,
        overflow_events=0,
        area_measurable=True,  # multi-pass CAN measure area!
        conflict_pairs=pairs,
        pair_overlap_map=ov_map,
    )


@dataclass
class _PairStat:
    fid_a: str
    fid_b: str
    layer_a: int
    layer_b: int
    pri_a: int
    pri_b: int
    overlap_pixels: int
    sum_x: float
    sum_y: float
    roi_bbox: Tuple[int, int, int, int]


@dataclass
class ConflictUndoDelta:
    """Lightweight O(k_neighbors) transaction record for rolling back incremental conflict updates."""

    old_items: Dict[str, Optional[_RasterItem]]
    old_pair_stats: Dict[Tuple[str, str], Optional[_PairStat]]
    old_tile_stats: Dict[Tuple[int, int], Tuple[int, float, int, int]]
    old_total_conflict_pixels: int
    old_weighted_conflict_pixels: float
    old_overflow_pixels: int
    old_overflow_events: int


class IncrementalConflictEngine:
    """O(k_neighbors) tiled incremental conflict ID buffer engine for iterative solvers.

    Produces pixel-exact identical ConflictPair and weighted_conflict_pixels to full
    Tile-Streaming run_multislot_buffer while avoiding full-scene re-rasterization per iteration.
    """

    def __init__(self, scene: MapScene, k_slots: int = 8, tile_size: int = 64) -> None:
        self.w = scene.width
        self.h = scene.height
        self.k_slots = k_slots
        self.tile_size = tile_size
        self.nx = (self.w + tile_size - 1) // tile_size
        self.ny = (self.h + tile_size - 1) // tile_size

        items, idx_to_meta = _rasterize_items(scene)
        self.items_by_fid: Dict[str, _RasterItem] = {it.fid: it for it in items}
        self.idx_to_meta: Dict[int, Tuple[str, int, int]] = dict(idx_to_meta)
        self.next_idx = max(idx_to_meta.keys(), default=0) + 1
        self.tile_buckets: List[Set[str]] = [set() for _ in range(self.nx * self.ny)]
        for it in items:
            self._add_to_buckets(it)

        self.tile_slots = np.zeros((tile_size, tile_size, k_slots), dtype=np.uint16)
        self.tile_counts = np.zeros((tile_size, tile_size), dtype=np.uint16)
        self.tile_stats: Dict[Tuple[int, int], Tuple[int, float, int, int]] = {}
        self.pair_stats: Dict[Tuple[str, str], _PairStat] = {}

        self.total_conflict_pixels = 0
        self.weighted_conflict_pixels = 0.0
        self.overflow_pixels = 0
        self.overflow_events = 0

        self._init_all(scene)

    def _tile_range(self, bb: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        tx_a = max(0, bb[0] // self.tile_size)
        tx_b = min(self.nx - 1, (bb[2] - 1) // self.tile_size)
        ty_a = max(0, bb[1] // self.tile_size)
        ty_b = min(self.ny - 1, (bb[3] - 1) // self.tile_size)
        return tx_a, tx_b, ty_a, ty_b

    def _add_to_buckets(self, it: _RasterItem) -> None:
        tx_a, tx_b, ty_a, ty_b = self._tile_range(it.bbox)
        for ty in range(ty_a, ty_b + 1):
            row_off = ty * self.nx
            for tx in range(tx_a, tx_b + 1):
                self.tile_buckets[row_off + tx].add(it.fid)

    def _remove_from_buckets(self, it: _RasterItem) -> None:
        tx_a, tx_b, ty_a, ty_b = self._tile_range(it.bbox)
        for ty in range(ty_a, ty_b + 1):
            row_off = ty * self.nx
            for tx in range(tx_a, tx_b + 1):
                self.tile_buckets[row_off + tx].discard(it.fid)

    def _pairwise_intersect(
        self, scene: MapScene, ia: _RasterItem, ib: _RasterItem, ma: np.ndarray, mb: np.ndarray
    ) -> Optional[_PairStat]:
        if is_legal_intersection(scene, ia.fid, ia.layer, ib.fid, ib.layer):
            return None
        ix0 = max(ia.bbox[0], ib.bbox[0])
        iy0 = max(ia.bbox[1], ib.bbox[1])
        ix1 = min(ia.bbox[2], ib.bbox[2])
        iy1 = min(ia.bbox[3], ib.bbox[3])
        if ix1 <= ix0 or iy1 <= iy0:
            return None
        sa = ma[iy0 - ia.bbox[1] : iy1 - ia.bbox[1], ix0 - ia.bbox[0] : ix1 - ia.bbox[0]]
        sb = mb[iy0 - ib.bbox[1] : iy1 - ib.bbox[1], ix0 - ib.bbox[0] : ix1 - ib.bbox[0]]
        inter = sa & sb
        ys, xs = np.nonzero(inter)
        cnt = int(ys.size)
        if cnt <= 0:
            return None
        sx = float(np.sum(xs)) + float(ix0) * cnt
        sy = float(np.sum(ys)) + float(iy0) * cnt
        rx0 = ix0 + int(np.min(xs))
        ry0 = iy0 + int(np.min(ys))
        rx1 = ix0 + int(np.max(xs))
        ry1 = iy0 + int(np.max(ys))
        if ia.fid <= ib.fid:
            fa, fb, la, lb, pa, pb = ia.fid, ib.fid, ia.layer, ib.layer, ia.priority, ib.priority
        else:
            fa, fb, la, lb, pa, pb = ib.fid, ia.fid, ib.layer, ia.layer, ib.priority, ia.priority
        return _PairStat(fa, fb, la, lb, pa, pb, cnt, sx, sy, (rx0, ry0, rx1, ry1))

    def _recompute_tile(self, scene: MapScene, tx: int, ty: int, unpacked_cache: Dict[int, np.ndarray]) -> Tuple[int, float, int, int]:
        fids = self.tile_buckets[ty * self.nx + tx]
        if len(fids) < 2:
            return (0, 0.0, 0, 0)
        t_items = [self.items_by_fid[f] for f in fids if f in self.items_by_fid]
        t_items.sort(key=lambda x: x.idx)
        tx0 = tx * self.tile_size
        ty0 = ty * self.tile_size
        tx1 = min(self.w, tx0 + self.tile_size)
        ty1 = min(self.h, ty0 + self.tile_size)
        if len(t_items) >= 65535 and self.tile_slots.dtype != np.uint32:
            self.tile_slots = self.tile_slots.astype(np.uint32)
        return _process_tile_multislot(
            scene,
            t_items,
            tx0,
            ty0,
            tx1,
            ty1,
            self.tile_slots,
            self.tile_counts,
            self.k_slots,
            self.idx_to_meta,
            unpacked_cache,
        )

    def _init_all(self, scene: MapScene) -> None:
        all_items = sorted(self.items_by_fid.values(), key=lambda x: x.idx)
        unpacked: Dict[int, np.ndarray] = {}
        # Pair stats via candidate tile neighbors
        checked_pairs: Set[Tuple[str, str]] = set()
        for ty in range(self.ny):
            for tx in range(self.nx):
                fids = sorted(self.tile_buckets[ty * self.nx + tx])
                if len(fids) < 2:
                    self.tile_stats[(tx, ty)] = (0, 0.0, 0, 0)
                    continue
                # Tile stats
                st = self._recompute_tile(scene, tx, ty, unpacked)
                self.tile_stats[(tx, ty)] = st
                self.total_conflict_pixels += st[0]
                self.weighted_conflict_pixels += st[1]
                self.overflow_pixels += st[2]
                self.overflow_events += st[3]
                # Pair stats
                for i in range(len(fids)):
                    fa = fids[i]
                    ia = self.items_by_fid[fa]
                    for j in range(i + 1, len(fids)):
                        fb = fids[j]
                        k = (fa, fb) if fa <= fb else (fb, fa)
                        if k in checked_pairs:
                            continue
                        checked_pairs.add(k)
                        ib = self.items_by_fid[fb]
                        ma = unpacked.get(ia.idx)
                        if ma is None:
                            ma = ia.unpack()
                            unpacked[ia.idx] = ma
                        mb = unpacked.get(ib.idx)
                        if mb is None:
                            mb = ib.unpack()
                            unpacked[ib.idx] = mb
                        ps = self._pairwise_intersect(scene, ia, ib, ma, mb)
                        if ps is not None:
                            self.pair_stats[k] = ps
        unpacked.clear()

    def apply_and_update(self, scene: MapScene, changed_fids: List[str]) -> ConflictUndoDelta:
        """Incrementally update only changed features, their tile stats, and overlapping neighbor pairs."""
        old_items: Dict[str, Optional[_RasterItem]] = {}
        old_pair_stats: Dict[Tuple[str, str], Optional[_PairStat]] = {}
        old_tile_stats: Dict[Tuple[int, int], Tuple[int, float, int, int]] = {}

        dirty_tiles: Set[Tuple[int, int]] = set()
        changed_set = set(changed_fids)

        for fid in changed_set:
            old_it = self.items_by_fid.get(fid)
            old_items[fid] = old_it
            if old_it is not None:
                tx_a, tx_b, ty_a, ty_b = self._tile_range(old_it.bbox)
                for ty in range(ty_a, ty_b + 1):
                    for tx in range(tx_a, tx_b + 1):
                        dirty_tiles.add((tx, ty))
                self._remove_from_buckets(old_it)
                del self.items_by_fid[fid]

        # Re-rasterize changed active features
        new_items: Dict[str, _RasterItem] = {}
        for fid in changed_set:
            old_it = old_items[fid]
            idx = old_it.idx if old_it is not None else self.next_idx
            if old_it is None:
                self.next_idx += 1
            new_it = _rasterize_feature_obj(scene, fid, idx)
            if new_it is not None:
                self.idx_to_meta[idx] = (new_it.fid, new_it.layer, new_it.priority)
                self.items_by_fid[fid] = new_it
                self._add_to_buckets(new_it)
                new_items[fid] = new_it
                tx_a, tx_b, ty_a, ty_b = self._tile_range(new_it.bbox)
                for ty in range(ty_a, ty_b + 1):
                    for tx in range(tx_a, tx_b + 1):
                        dirty_tiles.add((tx, ty))

        # Remove old pairs involving changed_set
        for k in list(self.pair_stats.keys()):
            if k[0] in changed_set or k[1] in changed_set:
                old_pair_stats[k] = self.pair_stats.pop(k)

        # Recompute pairs between changed items and candidate neighbors in dirty tiles
        neighbor_fids: Set[str] = set()
        for tx, ty in dirty_tiles:
            neighbor_fids.update(self.tile_buckets[ty * self.nx + tx])

        unpacked: Dict[int, np.ndarray] = {}
        checked_pairs: Set[Tuple[str, str]] = set()
        for fid in changed_set:
            ia = new_items.get(fid)
            if ia is None:
                continue
            for nfid in neighbor_fids:
                if nfid == fid:
                    continue
                ib = self.items_by_fid.get(nfid)
                if ib is None:
                    continue
                k = (fid, nfid) if fid <= nfid else (nfid, fid)
                if k in checked_pairs:
                    continue
                checked_pairs.add(k)
                if k not in old_pair_stats:
                    old_pair_stats[k] = None
                ma = unpacked.get(ia.idx)
                if ma is None:
                    ma = ia.unpack()
                    unpacked[ia.idx] = ma
                mb = unpacked.get(ib.idx)
                if mb is None:
                    mb = ib.unpack()
                    unpacked[ib.idx] = mb
                ps = self._pairwise_intersect(scene, ia, ib, ma, mb)
                if ps is not None:
                    self.pair_stats[k] = ps

        delta = ConflictUndoDelta(
            old_items=old_items,
            old_pair_stats=old_pair_stats,
            old_tile_stats=old_tile_stats,
            old_total_conflict_pixels=self.total_conflict_pixels,
            old_weighted_conflict_pixels=self.weighted_conflict_pixels,
            old_overflow_pixels=self.overflow_pixels,
            old_overflow_events=self.overflow_events,
        )

        # Recompute dirty tiles
        for tx, ty in dirty_tiles:
            prev_st = self.tile_stats.get((tx, ty), (0, 0.0, 0, 0))
            old_tile_stats[(tx, ty)] = prev_st
            new_st = self._recompute_tile(scene, tx, ty, unpacked)
            self.tile_stats[(tx, ty)] = new_st
            self.total_conflict_pixels += new_st[0] - prev_st[0]
            self.weighted_conflict_pixels += new_st[1] - prev_st[1]
            self.overflow_pixels += new_st[2] - prev_st[2]
            self.overflow_events += new_st[3] - prev_st[3]

        unpacked.clear()
        return delta

    def rollback(self, delta: ConflictUndoDelta) -> None:
        """Restore exact pre-action masks, pairs, and tile statistics in O(k_neighbors)."""
        for fid, old_it in delta.old_items.items():
            cur_it = self.items_by_fid.pop(fid, None)
            if cur_it is not None:
                self._remove_from_buckets(cur_it)
            if old_it is not None:
                self.items_by_fid[fid] = old_it
                self.idx_to_meta[old_it.idx] = (old_it.fid, old_it.layer, old_it.priority)
                self._add_to_buckets(old_it)
        for k, old_ps in delta.old_pair_stats.items():
            if old_ps is None:
                self.pair_stats.pop(k, None)
            else:
                self.pair_stats[k] = old_ps
        for tk, old_st in delta.old_tile_stats.items():
            self.tile_stats[tk] = old_st
        self.total_conflict_pixels = delta.old_total_conflict_pixels
        self.weighted_conflict_pixels = delta.old_weighted_conflict_pixels
        self.overflow_pixels = delta.old_overflow_pixels
        self.overflow_events = delta.old_overflow_events

    def to_buffer_metrics(self, min_pair_pixels: int = 1) -> BufferMetrics:
        pairs: List[ConflictPair] = []
        ov_map: Dict[Tuple[str, str], int] = {}
        for k, ps in self.pair_stats.items():
            if ps.overlap_pixels < min_pair_pixels:
                continue
            pw = pair_weight(ps.layer_a, ps.layer_b)
            wscore = ps.overlap_pixels * pw * (0.5 + 0.005 * (ps.pri_a + ps.pri_b))
            ov_map[k] = ps.overlap_pixels
            pairs.append(
                ConflictPair(
                    fid_a=ps.fid_a,
                    fid_b=ps.fid_b,
                    layer_a=ps.layer_a,
                    layer_b=ps.layer_b,
                    pair_type=f"{layer_name(ps.layer_a)}-{layer_name(ps.layer_b)}",
                    overlap_pixels=ps.overlap_pixels,
                    weighted_score=round(wscore, 2),
                    centroid=(ps.sum_x / ps.overlap_pixels, ps.sum_y / ps.overlap_pixels),
                    roi_bbox=ps.roi_bbox,
                )
            )
        pairs.sort(key=lambda c: -c.weighted_score)
        packed_kb = sum(it.nbytes for it in self.items_by_fid.values()) / 1024.0
        mem_kb = (self.tile_slots.nbytes + self.tile_counts.nbytes) / 1024.0 + packed_kb + self.overflow_pixels * 0.064
        return BufferMetrics(
            mode_name=f"Multi-Slot (1-Pass Incremental, K={self.k_slots})",
            render_passes=1,
            elapsed_ms=0.0,
            peak_mem_kb=round(mem_kb, 1),
            total_conflict_pixels=self.total_conflict_pixels,
            weighted_conflict_pixels=round(self.weighted_conflict_pixels, 2),
            overflow_pixels=self.overflow_pixels,
            overflow_events=self.overflow_events,
            area_measurable=True,
            conflict_pairs=pairs,
            pair_overlap_map=ov_map,
        )


def render_rgb_scene(
    scene: MapScene,
    conflict_pairs: Optional[List[ConflictPair]] = None,
    highlight_violations: Optional[List[str]] = None,
    title: Optional[str] = None,
    subtitle: Optional[str] = None,
) -> Image.Image:
    """Render clean vector map RGB preview with CJK+Latin support."""
    img = Image.new("RGB", (scene.width, scene.height), (247, 245, 238))
    dr = ImageDraw.Draw(img, "RGBA")

    for wt in scene.waters:
        if wt.kind == "polygon":
            dr.polygon(wt.geom, fill=(173, 214, 240, 255), outline=(120, 175, 215, 255))
            for h_ring in wt.holes:
                dr.polygon(h_ring, fill=(247, 245, 238, 255))
        else:
            dr.line(wt.geom, fill=(134, 189, 226, 255), width=max(3, int(wt.width) + 3), joint="curve")
            dr.line(wt.geom, fill=(173, 214, 240, 255), width=max(2, int(wt.width)), joint="curve")

    for rd in sorted(scene.roads, key=lambda r: r.priority):
        casing_col = (182, 145, 92, 255) if rd.road_class == "arterial" else (175, 172, 165, 255)
        fill_col = (248, 212, 134, 255) if rd.road_class == "arterial" else (255, 253, 246, 255)
        dr.line(rd.pts, fill=casing_col, width=max(3, int(rd.width) + 2), joint="curve")
        dr.line(rd.pts, fill=fill_col, width=max(2, int(rd.width)), joint="curve")

    viol_set = set(highlight_violations or [])
    for b in scene.buildings:
        if b.dropped or len(b.poly) < 3:
            continue
        if b.fid in viol_set:
            fill = (235, 90, 80, 220)
            outline = (165, 20, 20, 255)
        elif len(b.merged_from) > 0:
            fill = (196, 178, 152, 240)
            outline = (110, 92, 70, 255)
        elif b.is_landmark:
            fill = (224, 158, 108, 245)
            outline = (140, 82, 42, 255)
        else:
            fill = (214, 206, 192, 240)
            outline = (145, 138, 128, 255)
        dr.polygon(b.poly, fill=fill, outline=outline)

    if conflict_pairs:
        for cp in conflict_pairs[:35]:
            x0, y0, x1, y1 = cp.roi_bbox
            dr.rectangle((x0, y0, x1, y1), outline=(225, 40, 40, 210), width=2)

    for lb in scene.labels:
        if lb.dropped:
            continue
        if lb.leader_line and lb.displacement > 4.0:
            dr.line([lb.anchor, lb.center], fill=(75, 85, 95, 200), width=1)
            dr.ellipse(
                (lb.anchor[0] - 2, lb.anchor[1] - 2, lb.anchor[0] + 2, lb.anchor[1] + 2),
                fill=(60, 70, 80, 220),
            )

    for lb in sorted(scene.labels, key=lambda l: l.priority):
        if lb.dropped:
            continue
        font = load_cjk_font(lb.font_size)
        x0, y0, x1, y1 = lb.bbox
        bg = (255, 250, 240, 235) if lb.priority >= 80 else (255, 255, 255, 225)
        border = (170, 95, 45, 240) if lb.priority >= 80 else (110, 120, 135, 220)
        dr.rounded_rectangle((x0, y0, x1, y1), radius=3, fill=bg, outline=border, width=1)
        dr.text((x0 + 4, y0 + 2), lb.text, fill=(30, 35, 42, 255), font=font)

    if title:
        title_font = load_cjk_font(15)
        sub_font = load_cjk_font(12)
        dr.rectangle((8, 8, scene.width - 8, 56), fill=(255, 255, 255, 230), outline=(200, 200, 195, 255))
        dr.text((18, 11), title, fill=(25, 30, 38, 255), font=title_font)
        if subtitle:
            dr.text((18, 33), subtitle, fill=(85, 95, 105, 255), font=sub_font)

    return img
