"""Regression tests for delayed exits, blocked exits and frozen landmarks."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from models import MapScene, BuildingFeature, RoadFeature
from repair import repair
from sweep import swept_barrier
from topology_corridor import check_building_topology

def example():
    p=[(100,100),(120,100),(120,125),(100,125)]
    b=BuildingFeature('b',p,p)
    r=RoadFeature('r',[(99,110),(99,115)],width=12)
    return MapScene('test',buildings=[b],roads=[r]),b

def main():
    s,b=example()
    assert swept_barrier(s,b,4,0)=='r' and swept_barrier(s,b,6,0) is None
    assert repair(s)['actions']==[('b',6.,0.)]
    assert not check_building_topology(s,b) and not repair(s)['actions']
    s,b=example()
    s.roads.append(RoadFeature('next',[(122,70),(122,160)],width=1))
    assert not repair(s)['actions'] and b.poly==b.origin_poly
    s,b=example()
    b.is_landmark=True
    assert not repair(s)['actions']
    s.allow_exit=False
    try:repair(s)
    except ValueError:pass
    else:raise AssertionError('Strict mode must reject repairs')
    print('PASS delayed exit, second obstacle, rerun, landmark, strict mode')
if __name__=='__main__':main()
