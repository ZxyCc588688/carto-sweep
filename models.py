"""Vector map scene models with O(1) lookups, multi-barrier topology, and fast Undo transactions."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from geom_kernel import (
    BBox,
    Point,
    SpatialGrid,
    point_on_surface,
    poly_bbox,
    polygon_area,
    polygon_centroid,
)


@dataclass
class WaterFeature:
    """Waterway polyline or waterbody polygon acting as strict topological barrier."""

    fid: str
    kind: str  # "line" | "polygon"
    geom: List[Point]
    holes: List[List[Point]] = field(default_factory=list)
    width: float = 18.0
    priority: int = 100
    name: str = ""


@dataclass
class RoadFeature:
    """Road polyline with bridge/tunnel/layer attributes and graph node endpoints."""

    fid: str
    pts: List[Point]
    width: float = 10.0
    road_class: str = "secondary"
    layer: int = 0
    is_bridge: bool = False
    is_tunnel: bool = False
    priority: int = 75
    name: str = ""
    node_start: Optional[int] = None
    node_end: Optional[int] = None


@dataclass
class BuildingFeature:
    """Building polygon supporting holes, area centroid, and per-barrier side invariants."""

    fid: str
    poly: List[Point]
    origin_poly: List[Point]
    holes: List[List[Point]] = field(default_factory=list)
    barrier_sides: Dict[str, int] = field(default_factory=dict)
    priority: int = 50
    is_landmark: bool = False
    area_orig: float = 0.0
    merged_from: List[str] = field(default_factory=list)
    dropped: bool = False

    def __post_init__(self) -> None:
        if self.area_orig <= 0.0 and self.origin_poly:
            self.area_orig = polygon_area(self.origin_poly, self.holes)

    @property
    def area(self) -> float:
        return polygon_area(self.poly, self.holes)

    @property
    def centroid(self) -> Point:
        return polygon_centroid(self.poly)

    @property
    def surface_point(self) -> Point:
        return point_on_surface(self.poly, self.holes)

    @property
    def origin_centroid(self) -> Point:
        return polygon_centroid(self.origin_poly)

    @property
    def displacement(self) -> float:
        cx, cy = self.centroid
        ox, oy = self.origin_centroid
        return ((cx - ox) ** 2 + (cy - oy) ** 2) ** 0.5

    @property
    def bbox(self) -> BBox:
        return poly_bbox(self.poly)


@dataclass
class LabelFeature:
    """Map label with real font-measured bounding box."""

    fid: str
    text: str
    target_fid: str
    anchor: Point
    offset: Point = (0.0, 0.0)
    box_w: float = 64.0
    box_h: float = 18.0
    priority: int = 50
    font_size: int = 12
    dropped: bool = False
    leader_line: bool = False

    @property
    def center(self) -> Point:
        return (self.anchor[0] + self.offset[0], self.anchor[1] + self.offset[1])

    @property
    def bbox(self) -> BBox:
        cx, cy = self.center
        hw = self.box_w * 0.5
        hh = self.box_h * 0.5
        return (cx - hw, cy - hh, cx + hw, cy + hh)

    @property
    def displacement(self) -> float:
        return (self.offset[0] ** 2 + self.offset[1] ** 2) ** 0.5


@dataclass
class UndoRecord:
    """Lightweight transaction record for atomic action rollback without full deepcopy."""

    kind: str  # "label" | "building" | "merge"
    fid: str
    prev_offset: Optional[Point] = None
    prev_dropped: Optional[bool] = None
    prev_leader: Optional[bool] = None
    prev_poly: Optional[List[Point]] = None
    prev_holes: Optional[List[List[Point]]] = None
    prev_priority: Optional[int] = None
    prev_merged_from: Optional[List[str]] = None
    prev_origin_poly: Optional[List[Point]] = None
    prev_area_orig: Optional[float] = None
    prev_barrier_sides: Optional[Dict[str, int]] = None
    peer_fid: Optional[str] = None
    peer_prev_dropped: Optional[bool] = None


class MapScene:
    """Vector map scene with O(1) feature lookup, spatial index, and atomic Undo."""

    legacy_sweep = False
    allow_exit = True

    def __init__(
        self,
        name: str,
        width: int = 960,
        height: int = 720,
        scale_src: int = 5000,
        scale_tgt: int = 25000,
        crs: str = "LOCAL_METRIC_WGS84",
        meters_per_px: float = 0.6,
        waters: Optional[List[WaterFeature]] = None,
        roads: Optional[List[RoadFeature]] = None,
        buildings: Optional[List[BuildingFeature]] = None,
        labels: Optional[List[LabelFeature]] = None,
        symbol_profile: str = "standard",
        effective_scale: int = 0,
        osm_clean_stats: Optional[Dict[str, int]] = None,
    ) -> None:
        self.name = name
        self.width = width
        self.height = height
        self.scale_src = scale_src
        self.scale_tgt = scale_tgt
        self.crs = crs
        self.meters_per_px = meters_per_px
        self.symbol_profile = symbol_profile
        self.effective_scale = effective_scale
        self.osm_clean_stats: Dict[str, int] = dict(osm_clean_stats) if osm_clean_stats else {}
        self.waters: List[WaterFeature] = waters or []
        self.roads: List[RoadFeature] = roads or []
        self.buildings: List[BuildingFeature] = buildings or []
        self.labels: List[LabelFeature] = labels or []
        self._bmap: Dict[str, BuildingFeature] = {b.fid: b for b in self.buildings}
        self._lmap: Dict[str, LabelFeature] = {l.fid: l for l in self.labels}
        self._wmap: Dict[str, WaterFeature] = {w.fid: w for w in self.waters}
        self._rmap: Dict[str, RoadFeature] = {r.fid: r for r in self.roads}
        self.b_grid = SpatialGrid(cell_size=48.0)
        for b in self.buildings:
            if not b.dropped and b.poly:
                self.b_grid.insert(b.fid, b.bbox)

    def rebuild_indices(self) -> None:
        self._bmap = {b.fid: b for b in self.buildings}
        self._lmap = {l.fid: l for l in self.labels}
        self._wmap = {w.fid: w for w in self.waters}
        self._rmap = {r.fid: r for r in self.roads}
        self.b_grid = SpatialGrid(cell_size=48.0)
        for b in self.buildings:
            if not b.dropped and b.poly:
                self.b_grid.insert(b.fid, b.bbox)

    def clone(self) -> "MapScene":
        cloned = copy.deepcopy(self)
        return cloned

    def get_building(self, fid: str) -> Optional[BuildingFeature]:
        return self._bmap.get(fid)

    def get_label(self, fid: str) -> Optional[LabelFeature]:
        return self._lmap.get(fid)

    def get_water(self, fid: str) -> Optional[WaterFeature]:
        return self._wmap.get(fid)

    def get_road(self, fid: str) -> Optional[RoadFeature]:
        return self._rmap.get(fid)

    def update_building_grid(self, b: BuildingFeature) -> None:
        if b.dropped or not b.poly:
            self.b_grid.remove(b.fid)
        else:
            self.b_grid.update(b.fid, b.bbox)

    def rollback_undo(self, rec: UndoRecord) -> None:
        """Restore scene state atomically from a lightweight UndoRecord."""
        if rec.kind == "label":
            lb = self.get_label(rec.fid)
            if lb is not None:
                if rec.prev_offset is not None:
                    lb.offset = rec.prev_offset
                if rec.prev_dropped is not None:
                    lb.dropped = rec.prev_dropped
                if rec.prev_leader is not None:
                    lb.leader_line = rec.prev_leader
        elif rec.kind == "building":
            b = self.get_building(rec.fid)
            if b is not None:
                if rec.prev_poly is not None:
                    b.poly = rec.prev_poly
                if rec.prev_holes is not None:
                    b.holes = rec.prev_holes
                if rec.prev_dropped is not None:
                    b.dropped = rec.prev_dropped
                self.update_building_grid(b)
        elif rec.kind == "merge":
            ba = self.get_building(rec.fid)
            bb = self.get_building(rec.peer_fid or "")
            if ba is not None:
                if rec.prev_poly is not None:
                    ba.poly = rec.prev_poly
                if rec.prev_holes is not None:
                    ba.holes = rec.prev_holes
                if rec.prev_priority is not None:
                    ba.priority = rec.prev_priority
                if rec.prev_merged_from is not None:
                    ba.merged_from = list(rec.prev_merged_from)
                if rec.prev_origin_poly is not None:
                    ba.origin_poly = list(rec.prev_origin_poly)
                if rec.prev_area_orig is not None:
                    ba.area_orig = rec.prev_area_orig
                if rec.prev_barrier_sides is not None:
                    ba.barrier_sides = dict(rec.prev_barrier_sides)
                self.update_building_grid(ba)
            if bb is not None and rec.peer_prev_dropped is not None:
                bb.dropped = rec.peer_prev_dropped
                self.update_building_grid(bb)
