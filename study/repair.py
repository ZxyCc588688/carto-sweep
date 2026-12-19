"""Optional second pass for unresolved building/road and building/water contacts."""
import math
from copy import copy
import solvers
from geom_kernel import bbox_overlap, poly_bbox, polygons_interior_overlap
from sweep import swept_barrier, translated
from topology_corridor import check_building_topology
from multislot_buffer import IncrementalConflictEngine

def repair(scene):
    if scene.legacy_sweep or not scene.allow_exit:
        raise ValueError('Requires safe exit mode')
    obstacles=[(r,poly_bbox(r.pts)) for r in scene.roads if not(r.is_bridge or r.is_tunnel)]
    water=[(w,poly_bbox(w.geom)) for w in scene.waters]
    engine=IncrementalConflictEngine(scene)
    accepted=[]
    probes=0
    for b in sorted(scene.buildings,key=lambda item:item.fid):
        if b.dropped or b.is_landmark or b.merged_from:continue
        local=copy(scene)
        box=b.bbox
        local.roads=[r for r,bb in obstacles if bbox_overlap(box,bb,17+r.width/2)]
        local.waters=[w for w,bb in water if bbox_overlap(box,bb,17+w.width/2)]
        if not any(v.vtype in ('road_cross','water_intrusion') for v in check_building_topology(local,b)):continue
        cx,cy=b.centroid
        ox,oy=b.origin_centroid
        sp=b.surface_point
        nearby=[scene.get_building(fid) for fid in sorted(scene.b_grid.query(box,margin=17)) if fid!=b.fid]
        def candidates():
            nonlocal probes
            directions=[(math.cos(i*math.pi/8),math.sin(i*math.pi/8)) for i in range(16)]
            for d in (1,2,4,6,8,12,16):
                for ux,uy in directions:
                    dx,dy=d*ux,d*uy
                    if math.hypot(cx+dx-ox,cy+dy-oy)>26:continue
                    probes+=1
                    if swept_barrier(local,b,dx,dy) is not None:continue
                    # Supplement the production endpoint check with sampled neighbor checks.
                    if any(polygons_interior_overlap(translated(b.poly,j*ux,j*uy),other.poly,
                           [translated(h,j*ux,j*uy) for h in b.holes],other.holes)
                           for other in nearby if other and not other.dropped
                           and bbox_overlap(poly_bbox(b.poly+translated(b.poly,dx,dy)),other.bbox)
                           for j in range(1,d+1)):continue
                    yield dx,dy
        for dx,dy in candidates():
            undo=solvers.apply_action_with_undo(scene,dict(op='shift_building',fid=b.fid,dx=dx,dy=dy))
            if undo is None:continue
            if not check_building_topology(scene,b,prev_surface_pt=sp):
                before=engine.total_conflict_pixels,engine.weighted_conflict_pixels
                pairs={k:v.overlap_pixels for k,v in engine.pair_stats.items() if b.fid in k}
                delta=engine.apply_and_update(scene,[b.fid])
                if (engine.total_conflict_pixels<=before[0] and engine.weighted_conflict_pixels<=before[1]+1e-8
                    and all(v.overlap_pixels<=pairs.get(k,0) for k,v in engine.pair_stats.items() if b.fid in k)):
                    accepted.append((b.fid,dx,dy))
                    break
                engine.rollback(delta)
            scene.rollback_undo(undo)
    return dict(actions=accepted,probes=probes)
