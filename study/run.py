"""Capture only committed building translations, then score endpoint metrics."""
import json,sys,os
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import time,hashlib


HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT))
import solvers
from repair import repair
from models import MapScene
from validation.reference import evidence,classify
from sweep import swept_barrier
import metrics as bench
DATA=ROOT/"data"

def read(path):
    return json.loads(path.read_text(encoding="utf8"))

def job(spec):
    cohort,tid,prof,mode=spec
    base=ROOT/"output"/cohort
    source=DATA
    s=bench.load_osm_tile(str(source/(tid+".json")),scale_tgt=5000 if prof=="standard" else 25000,symbol_profile=prof)
    s.legacy_sweep=mode=="legacy"
    s.allow_exit=mode=="exit"
    comp=bench.count_road_components(s)
    def stats(sc):
        g=bench.compute_independent_ground_truth(sc)
        topo=bench.check_all_topology(sc,baseline_road_comps=comp,ignore_initial_b_fids=None)
        return g,{v.key for v in topo.violations}
    g0,k0=stats(s)
    apply=solvers.apply_action_with_undo
    rollback=MapScene.rollback_undo
    active={}
    def observe(sc,act):
        if act["op"]!="shift_building":
            return apply(sc,act)
        b=sc.get_building(act["fid"])
        poly,holes=b.poly,b.holes
        u=apply(sc,act)
        if u is not None:
            active[id(u)]=(u,dict(fid=b.fid,poly=poly,holes=holes,dx=act["dx"],dy=act["dy"]))
        return u
    def restore(sc,u):
        active.pop(id(u),None)
        rollback(sc,u)
    solvers.apply_action_with_undo,MapScene.rollback_undo=observe,restore
    try:
        start=time.perf_counter()
        tr=solvers.CartoV21Solver().solve(s)
        elapsed=time.perf_counter()-start
        final=tr.final_scene
        gb,kb=stats(final)
        n0=len(active)
        start=time.perf_counter()
        extra=repair(final)
        elapsed2=time.perf_counter()-start
    finally:
        solvers.apply_action_with_undo,MapScene.rollback_undo=apply,rollback
    g,k=stats(final)
    assert len(active)==n0+len(extra['actions'])
    def score(gt,keys):
        return dict(pair=100*(1-gt.total_gt_overlap_px/max(1,g0.total_gt_overlap_px)),
                    union=100*(1-gt.union_gt_overlap_px/max(1,g0.union_gt_overlap_px)),
                    new=len(keys-k0),resolved=len(k0-keys),remaining=len(keys),
                    pixels=gt.total_gt_overlap_px)
    rec=dict(tile=tid,profile=prof,sha256=hashlib.sha256((source/(tid+'.json')).read_bytes()).hexdigest(),
             buildings=len(s.buildings),labels=len(s.labels),retention=tr.label_retention_pct,
             initial=len(k0),base=score(gb,kb),after=score(g,k),base_seconds=elapsed,extra_seconds=elapsed2,
             introduced=sorted(k-kb),removed=sorted(kb-k),baseline_moves=n0,**extra,
             roads=[dict(fid=h.fid,line=h.pts,width=h.width) for h in s.roads if not(h.is_bridge or h.is_tunnel)],
             waters=[dict(fid=h.fid,line=h.geom,width=h.width,kind=h.kind,holes=h.holes) for h in s.waters])
    rec['moves']=[]
    for _,m in active.values():
        ev=evidence(m,rec)
        m['verdict'],m['flags']=classify(ev)
        m['stable']=classify(ev,1e-6)[0]==m['verdict']
        rec['moves'].append(m)
    (base/(s.name+'.json')).write_text(json.dumps(rec,ensure_ascii=False),encoding='utf8')
    return s.name,len(extra['actions']),len(kb-k),len(k-kb),round(elapsed2,2)
if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('cohort',choices=['known','fresh'])
    parser.add_argument('--workers',type=int,default=2)
    args=parser.parse_args()
    cohort=args.cohort
    folder=ROOT/'output'/cohort
    folder.mkdir(parents=True,exist_ok=False)
    ids=read(DATA/'manifest.json')[cohort]
    specs=[(cohort,t,p,'exit') for t in ids for p in ('standard','dense_symbol')]
    with ProcessPoolExecutor(args.workers) as pool:
        for r in pool.map(job,specs):print(*r,flush=True)
