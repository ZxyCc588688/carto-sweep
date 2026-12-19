"""Continuous rigid translation against closed polygon and capsule barriers."""
from geom_kernel import (bbox_overlap, point_in_polygon, point_in_ring, poly_bbox,
                         polygon_signed_area, seg_seg_distance)

EPS = 1e-8


def translated(ring, dx, dy):
    return [(x + dx, y + dy) for x, y in ring]


def edges(ring):
    return zip(ring, ring[1:] + ring[:1])


def swept_barrier(scene, building, dx, dy):
    """Strict mode tests the union. Exit mode tests entering strips and the final footprint."""
    if dx == dy == 0:
        return None
    poly = building.poly
    rings = [poly, *building.holes]
    end = translated(poly, dx, dy)
    box = poly_bbox(poly + end)
    allow_exit = scene.allow_exit
    footprint = end if allow_exit else poly
    holes = [translated(h, dx, dy) for h in building.holes] if allow_exit else building.holes
    strips = None

    def touches(line, radius):
        nonlocal strips
        limit = radius + EPS
        if len(line) < 2 or not bbox_overlap(box, poly_bbox(line), limit):
            return False
        if strips is None:
            # P + [0,v] is P union the swept boundary, including hole walls.
            strips = []
            for index, ring in enumerate(rings):
                sign = (1 if polygon_signed_area(ring) > 0 else -1) * (-1 if index else 1)
                for a, b in edges(ring):
                    quad = [a, b, *translated([b, a], dx, dy)]
                    # The outward normal is the right normal for a CCW exterior.
                    # A receding edge cannot cover new points. Still test its final edge.
                    if allow_exit and sign * ((b[1]-a[1])*dx - (b[0]-a[0])*dy) < 0:
                        quad = quad[2:]
                    strips.append((poly_bbox(quad), quad))
        for u, v in zip(line, line[1:]):
            sb = poly_bbox([u, v])
            if not bbox_overlap(box, sb, limit):
                continue
            if point_in_polygon(u, footprint, holes):
                return True
            for qb, quad in strips:
                if not bbox_overlap(qb, sb, limit):
                    continue
                if point_in_ring(u, quad) or any(
                    seg_seg_distance(a, b, u, v) <= limit for a, b in edges(quad)
                ):
                    return True
        return False

    for water in scene.waters:
        if water.kind == "polygon":
            if not bbox_overlap(box, poly_bbox(water.geom), EPS):
                continue
            if point_in_polygon(footprint[0], water.geom, water.holes) or any(
                touches(r + r[:1], 0) for r in [water.geom, *water.holes]
            ):
                return water.fid
        elif touches(water.geom, water.width / 2 + 0.5):
            return water.fid
    for road in scene.roads:
        if not (road.is_bridge or road.is_tunnel) and touches(road.pts, road.width / 2 + 0.5):
            return road.fid
    return None
