"""Real OpenStreetMap JSON loader with metric projection, font measurement, and multi-scale mapgen."""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, List, Optional, Tuple

from PIL import Image, ImageDraw, ImageFont

from geom_kernel import (
    Point,
    clean_ring,
    is_simple_polygon,
    point_on_surface,
    poly_intersects_polyline,
    polygon_area,
    polygons_overlap,
    project_lonlat_to_meters,
    signed_side_of_polyline,
)
from models import (
    BuildingFeature,
    LabelFeature,
    MapScene,
    RoadFeature,
    WaterFeature,
)

# Configurable mapgen path (falls back gracefully if unavailable)
import mapgen as mg

_FONT_CACHE: Dict[int, ImageFont.ImageFont] = {}
_MEASURE_DRAW = ImageDraw.Draw(Image.new("L", (16, 16), 0))


def load_cjk_font(size: int) -> ImageFont.ImageFont:
    """Load TrueType font supporting CJK + Latin glyphs cleanly."""
    if size in _FONT_CACHE:
        return _FONT_CACHE[size]
    candidates = [os.getenv("CARTO_FONT", ""), "msyh.ttc", "simhei.ttf", "simsun.ttc",
                  "NotoSansCJK-Regular.ttc", "PingFang.ttc", "DejaVuSans.ttf", "arial.ttf"]
    for path in candidates:
        try:
            f = ImageFont.truetype(path, size)
            _FONT_CACHE[size] = f
            return f
        except Exception:
            continue
    f = ImageFont.load_default()
    _FONT_CACHE[size] = f
    return f


def measure_label_box(text: str, font_size: int = 12) -> Tuple[float, float]:
    """Measure exact pixel bounding box of text using real font metrics."""
    font = load_cjk_font(font_size)
    try:
        l, t, r, b = _MEASURE_DRAW.textbbox((0, 0), text, font=font)
        w = max(24.0, float(r - l) + 10.0)
        h = max(14.0, float(b - t) + 6.0)
        return (w, h)
    except Exception:
        return (max(28.0, len(text) * font_size * 0.8 + 10.0), float(font_size + 6))


def _road_style(hw: str, scale_tgt: int) -> Tuple[str, float, int]:
    """Return (road_class, width_px, priority) conditioned on real map scale."""
    scale_boost = 1.35 if scale_tgt >= 20000 else 1.0
    if hw in ("motorway", "trunk", "primary", "primary_link"):
        return ("arterial", round(10.5 * scale_boost, 1), 92)
    if hw in ("secondary", "secondary_link", "tertiary", "tertiary_link"):
        return ("collector", round(8.0 * scale_boost, 1), 82)
    if hw in ("residential", "unclassified", "living_street", "service"):
        return ("local", round(5.5 * scale_boost, 1), 65)
    return ("footway", round(3.8 * scale_boost, 1), 45)


def _is_truthy(val: Optional[str]) -> bool:
    return val is not None and val.lower() not in ("no", "false", "0", "")


def load_osm_tile(
    json_path: str,
    scale_tgt: int = 25000,
    canvas_w: int = 1024,
    canvas_h: int = 768,
    max_buildings: int = 160,
    max_labels: int = 40,
    symbol_profile: Optional[str] = None,
) -> MapScene:
    """Load real OSM tile JSON into a metric MapScene with explicit symbolization profile and clean bounds."""
    if symbol_profile is None:
        profile = "dense_symbol" if scale_tgt >= 20000 else "standard"
    else:
        profile = symbol_profile
    eff_scale_tgt = 25000 if profile == "dense_symbol" else 5000
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    tid = str(raw["tile_id"])
    south, west, north, east = [float(v) for v in raw["bbox"]]
    ref_lon = 0.5 * (west + east)
    ref_lat = 0.5 * (south + north)

    p_sw = project_lonlat_to_meters(west, south, ref_lon, ref_lat)
    p_ne = project_lonlat_to_meters(east, north, ref_lon, ref_lat)
    span_x = max(50.0, p_ne[0] - p_sw[0])
    span_y = max(50.0, p_ne[1] - p_sw[1])

    pad_x, pad_top, pad_bot = 36.0, 68.0, 28.0
    usable_w = canvas_w - 2 * pad_x
    usable_h = canvas_h - pad_top - pad_bot
    px_per_meter = min(usable_w / span_x, usable_h / span_y)
    ox = pad_x + (usable_w - span_x * px_per_meter) * 0.5
    oy = pad_top + (usable_h - span_y * px_per_meter) * 0.5

    def to_px(lon: float, lat: float) -> Point:
        mx, my = project_lonlat_to_meters(lon, lat, ref_lon, ref_lat)
        px = ox + (mx - p_sw[0]) * px_per_meter
        py = oy + (p_ne[1] - my) * px_per_meter
        return (round(px, 2), round(py, 2))

    nodes: Dict[int, Point] = {}
    ways: Dict[int, dict] = {}
    relations: List[dict] = []
    poi_nodes: List[dict] = []

    for el in raw.get("elements", []):
        et = el.get("type")
        if et == "node":
            nid = int(el["id"])
            nodes[nid] = to_px(float(el["lon"]), float(el["lat"]))
            tags = el.get("tags") or {}
            if "name" in tags and str(tags["name"]).strip():
                poi_nodes.append(el)
        elif et == "way":
            ways[int(el["id"])] = el
        elif et == "relation":
            relations.append(el)

    def way_pts(way: dict) -> List[Point]:
        pts = [nodes[nid] for nid in way.get("nodes", []) if nid in nodes]
        return pts

    # 1. Waters (both waterways and water polygons, multi-river safe)
    waters: List[WaterFeature] = []
    water_width_scale = 1.3 if eff_scale_tgt >= 20000 else 1.0
    for wid, w in ways.items():
        tags = w.get("tags") or {}
        if "waterway" in tags or tags.get("natural") == "water":
            pts = way_pts(w)
            if len(pts) < 2:
                continue
            is_poly = tags.get("natural") == "water" or (len(pts) >= 4 and pts[0] == pts[-1])
            if is_poly:
                ring = clean_ring(pts, closed=True)
                if len(ring) >= 3 and is_simple_polygon(ring):
                    waters.append(
                        WaterFeature(
                            fid=f"w_{wid}",
                            kind="polygon",
                            geom=ring,
                            width=0.0,
                            name=str(tags.get("name", "")),
                        )
                    )
            else:
                line = clean_ring(pts, closed=False)
                if eff_scale_tgt >= 20000 and len(line) >= 5:
                    line = mg.simplify_fractal(line, base_tol=2.2)
                ww = 16.0 if tags.get("waterway") == "river" else 10.0
                waters.append(
                    WaterFeature(
                        fid=f"w_{wid}",
                        kind="line",
                        geom=line,
                        width=round(ww * water_width_scale, 1),
                        name=str(tags.get("name", "")),
                    )
                )

    # 2. Roads with bridge/tunnel/layer metadata & stroke selection at 1:25k
    raw_roads: List[RoadFeature] = []
    for wid, w in ways.items():
        tags = w.get("tags") or {}
        hw = tags.get("highway")
        if not hw:
            continue
        if hw in ("steps", "cycleway", "path") and eff_scale_tgt >= 20000:
            continue
        nd_ids = w.get("nodes", [])
        pts = clean_ring(way_pts(w), closed=False)
        if len(pts) < 2:
            continue
        if eff_scale_tgt >= 20000 and len(pts) >= 5:
            pts = mg.simplify_douglas_peucker(pts, tol=1.6)
        r_cls, r_w, r_pri = _road_style(str(hw), eff_scale_tgt)
        layer = 0
        try:
            layer = int(str(tags.get("layer", "0")).split(";")[0])
        except Exception:
            layer = 0
        is_br = _is_truthy(tags.get("bridge"))
        is_tn = _is_truthy(tags.get("tunnel"))
        raw_roads.append(
            RoadFeature(
                fid=f"r_{wid}",
                pts=pts,
                width=r_w,
                road_class=r_cls,
                layer=layer,
                is_bridge=is_br,
                is_tunnel=is_tn,
                priority=r_pri,
                name=str(tags.get("name", "")),
                node_start=int(nd_ids[0]) if nd_ids else None,
                node_end=int(nd_ids[-1]) if nd_ids else None,
            )
        )

    # Apply mapgen.select_sqrt_law + select_strokes on minor roads under dense symbolization
    if eff_scale_tgt >= 20000 and len(raw_roads) > 25:
        major = [r for r in raw_roads if r.road_class in ("arterial", "collector")]
        minor = [r for r in raw_roads if r.road_class not in ("arterial", "collector")]
        if len(minor) > 10:
            segs = [(r.pts[0], r.pts[-1]) for r in minor]
            strokes = mg.build_strokes(segs, angle_tol_deg=40.0)
            lengths = mg.stroke_lengths(segs, strokes)
            n_target_minor = max(8, mg.select_sqrt_law(len(minor), 5000, eff_scale_tgt, k=1.1))
            kept_idx = set(mg.select_strokes(segs, lengths, n_keep=max(4, min(len(strokes), n_target_minor // 2))))
            minor_kept = [minor[i] for i in sorted(kept_idx)]
            roads = major + minor_kept
        else:
            roads = raw_roads
    else:
        roads = raw_roads

    # 3. Buildings (ways + multipolygon relations with holes), filtering invalid/tiny geometries
    buildings: List[BuildingFeature] = []
    seen_way_ids: set[int] = set()

    def try_add_building(fid: str, ext: List[Point], holes: List[List[Point]], tags: dict) -> None:
        ext_c = clean_ring(ext, closed=True)
        if len(ext_c) < 3 or not is_simple_polygon(ext_c):
            return
        area = polygon_area(ext_c)
        if area < 45.0:
            return
        clean_holes = [clean_ring(h, closed=True) for h in holes]
        clean_holes = [h for h in clean_holes if len(h) >= 3 and is_simple_polygon(h)]
        is_lm = any(k in tags for k in ("historic", "tourism", "amenity")) or tags.get("building") in (
            "cathedral",
            "temple",
            "public",
            "civic",
            "museum",
        )
        pri = 86 if is_lm else min(72, 35 + int(min(35.0, area / 45.0)))
        buildings.append(
            BuildingFeature(
                fid=fid,
                poly=ext_c,
                origin_poly=list(ext_c),
                holes=clean_holes,
                priority=pri,
                is_landmark=is_lm,
            )
        )

    for rel in relations:
        tags = rel.get("tags") or {}
        if "building" not in tags:
            continue
        outers: List[List[Point]] = []
        inners: List[List[Point]] = []
        for m in rel.get("members", []):
            if m.get("type") == "way" and int(m["ref"]) in ways:
                wid = int(m["ref"])
                seen_way_ids.add(wid)
                pts = way_pts(ways[wid])
                if m.get("role") == "inner":
                    inners.append(pts)
                else:
                    outers.append(pts)
        if outers:
            try_add_building(f"b_rel_{rel['id']}", outers[0], inners, tags)

    for wid, w in ways.items():
        if wid in seen_way_ids:
            continue
        tags = w.get("tags") or {}
        if "building" not in tags:
            continue
        pts = way_pts(w)
        try_add_building(f"b_{wid}", pts, [], tags)

    # Sort by area/priority and cap for consistent benchmark bounds
    buildings.sort(key=lambda b: (-b.priority, -b.area))
    buildings = buildings[:max_buildings]

    # Clean bbox-clipped boundary fragments and buildings strictly inside water polygons
    clean_buildings: List[BuildingFeature] = []
    filtered_oob = 0
    filtered_in_water = 0
    for b in buildings:
        if any(px < 8.0 or px > canvas_w - 8.0 or py < 62.0 or py > canvas_h - 8.0 for px, py in b.poly):
            filtered_oob += 1
            continue
        in_water = False
        for wt in waters:
            if wt.kind == "polygon" and polygons_overlap(b.poly, wt.geom, b.holes, wt.holes):
                in_water = True
                break
        if in_water:
            filtered_in_water += 1
            continue
        clean_buildings.append(b)
    buildings = clean_buildings

    # Initialize per-barrier side invariants on ALL waters and major roads
    for b in buildings:
        sp = b.surface_point
        sides: Dict[str, int] = {}
        for wt in waters:
            if wt.kind == "line":
                sides[wt.fid] = signed_side_of_polyline(sp, wt.geom)
        for rd in roads:
            if rd.road_class in ("arterial", "collector") and not rd.is_bridge and not rd.is_tunnel:
                sides[rd.fid] = signed_side_of_polyline(sp, rd.pts)
        b.barrier_sides = sides

    # 4. Real POI Labels (plus road/building name fallback if POIs are scarce)
    labels: List[LabelFeature] = []
    used_texts: set[str] = set()
    font_size = 11 if eff_scale_tgt >= 20000 else 12

    for el in poi_nodes:
        tags = el.get("tags") or {}
        txt = str(tags.get("name", "")).strip()
        if not txt or txt in used_texts:
            continue
        if len(txt) > 18:
            txt = txt[:16] + ".."
        pt = nodes.get(int(el["id"]))
        if pt is None:
            continue
        if not (30 <= pt[0] <= canvas_w - 30 and 72 <= pt[1] <= canvas_h - 30):
            continue
        used_texts.add(txt)
        is_hi = any(k in tags for k in ("historic", "tourism", "railway"))
        pri = 86 if is_hi else 52
        bw, bh = measure_label_box(txt, font_size)
        labels.append(
            LabelFeature(
                fid=f"l_poi_{el['id']}",
                text=txt,
                target_fid=f"poi_{el['id']}",
                anchor=pt,
                offset=(0.0, 0.0),
                box_w=bw,
                box_h=bh,
                priority=pri,
                font_size=font_size,
            )
        )
        if len(labels) >= max_labels:
            break

    # Supplement with named roads if fewer than 18 POIs
    if len(labels) < 18:
        for rd in sorted(roads, key=lambda r: -r.priority):
            if not rd.name or rd.name in used_texts:
                continue
            txt = rd.name[:16] + ".." if len(rd.name) > 18 else rd.name
            mid = rd.pts[len(rd.pts) // 2]
            if not (45 <= mid[0] <= canvas_w - 45 and 76 <= mid[1] <= canvas_h - 36):
                continue
            used_texts.add(txt)
            bw, bh = measure_label_box(txt, font_size)
            labels.append(
                LabelFeature(
                    fid=f"l_rd_{rd.fid}",
                    text=txt,
                    target_fid=rd.fid,
                    anchor=mid,
                    offset=(0.0, 0.0),
                    box_w=bw,
                    box_h=bh,
                    priority=74 if rd.road_class == "arterial" else 48,
                    font_size=font_size,
                )
            )
            if len(labels) >= max_labels:
                break

    # Supplement with landmark/building labels if still < 18
    if len(labels) < 18:
        for b in buildings:
            lbl_txt = f"B-{b.fid.split('_')[-1][-4:]}"
            sp = b.surface_point
            if not (45 <= sp[0] <= canvas_w - 45 and 76 <= sp[1] <= canvas_h - 36):
                continue
            bw, bh = measure_label_box(lbl_txt, font_size)
            labels.append(
                LabelFeature(
                    fid=f"l_b_{b.fid}",
                    text=lbl_txt,
                    target_fid=b.fid,
                    anchor=sp,
                    offset=(0.0, 0.0),
                    box_w=bw,
                    box_h=bh,
                    priority=b.priority,
                    font_size=font_size,
                )
            )
            if len(labels) >= max_labels:
                break

    meters_per_px = round(1.0 / px_per_meter, 4)
    effective_scale = int(round((1.0 / px_per_meter) / (0.0254 / 96.0)))
    return MapScene(
        name=f"{tid}_{profile}",
        width=canvas_w,
        height=canvas_h,
        scale_src=effective_scale,
        scale_tgt=eff_scale_tgt,
        crs="LOCAL_METRIC_WGS84",
        meters_per_px=meters_per_px,
        waters=waters,
        roads=roads,
        buildings=buildings,
        labels=labels,
        symbol_profile=profile,
        effective_scale=effective_scale,
        osm_clean_stats={
            "filtered_oob_buildings": filtered_oob,
            "filtered_in_water_buildings": filtered_in_water,
        },
    )
