"""Analytic cases for full-footprint barrier checks."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from models import MapScene, BuildingFeature, RoadFeature, WaterFeature
from sweep import swept_barrier
from solvers import apply_action_with_undo
from topology_corridor import swept_path_crosses_barriers, compute_feasible_corridor


def rect(x, y, w, h):
    return [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]


def run():
    p = rect(100,100,1,12)
    b = BuildingFeature("b",p,p)
    road = RoadFeature("r",[(102.5,100),(102.5,101)],width=0.5)
    s = MapScene("corner",buildings=[b],roads=[road])
    move = dict(op="shift_building",fid="b",dx=4,dy=0)
    assert swept_path_crosses_barriers(s,b.surface_point,(104.5,106)) is None
    assert swept_barrier(s,b,4,0) == "r"
    assert apply_action_with_undo(s,move) is None and b.poly == p
    assert not any(x.angle_deg == 0 for x in compute_feasible_corridor(s,"b").safe_directions)
    for flag in ["is_bridge","is_tunnel"]:
        setattr(road,flag,True)
        assert swept_barrier(s,b,4,0) is None
        setattr(road,flag,False)
    road.pts = [(102,98),(110,98)]
    assert swept_barrier(s,b,4,0) is None
    road.width = 3
    assert swept_barrier(s,b,4,0) == "r"
    road.pts = [(100,100),(100,110)]
    assert swept_barrier(s,b,0,0) is None and swept_barrier(s,b,20,0) == "r"
    road.width = 1
    road.pts = [(99.5,104),(99.5,108)]
    assert swept_barrier(s,b,4,0) is None
    assert swept_barrier(s,b,.25,0) == "r"
    assert swept_barrier(s,b,-4,0) == "r"
    s.allow_exit = False
    assert swept_barrier(s,b,4,0) == "r"
    s.allow_exit = True
    s.roads.append(RoadFeature("next",[(103,103),(103,104)],width=.2))
    assert swept_barrier(s,b,4,0) == "next"
    s.roads = []
    w = WaterFeature("w","polygon",rect(102,101,.2,.4))
    s.waters = [w]
    assert swept_barrier(s,b,4,0) == "w"
    w.geom, w.holes = rect(80,80,80,80),[rect(90,90,40,40)]
    assert swept_barrier(s,b,4,0) is None
    b.poly = rect(100,100,24,24)
    b.holes = [rect(102,102,19,19)]
    w.geom,w.holes = rect(110,110,2,2),[]
    assert swept_barrier(s,b,4,0) is None and swept_barrier(s,b,10,0) == "w"
    old = (b.poly,b.holes)
    undo = apply_action_with_undo(s,move)
    assert b.holes[0][0] == (106,102)
    s.rollback_undo(undo)
    assert (b.poly,b.holes) == old
    b.holes = []
    b.poly = [(100,100),(130,100),(130,102),(102,102),(102,130),(100,130)]
    assert swept_barrier(s,b,4,0) is None and swept_barrier(s,b,12,0) == "w"
    s.waters = [WaterFeature("l","line",[(106,120),(106,121)],width=1)]
    assert swept_barrier(s,b,4,0) == "l"
    print("PASS sweep geometry, exceptions, corridor, apply and rollback")


if __name__ == "__main__":
    run()
