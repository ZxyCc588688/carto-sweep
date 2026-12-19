"""Run an offline paired example and export a comparison and metrics."""
import argparse
import json
from pathlib import Path
from PIL import Image, ImageDraw
from metrics import load_osm_tile, compute_independent_ground_truth, check_all_topology, count_road_components
from osm_loader import load_cjk_font
from multislot_buffer import render_rgb_scene
from solvers import CartoV21Solver
from study.repair import repair

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
CREDIT = 'Map data © OpenStreetMap contributors · ODbL 1.0 · openstreetmap.org/copyright'


def run(tile, profile, out):
    out.mkdir(parents=True, exist_ok=False)
    scene = load_osm_tile(str(DATA / (tile + '.json')), symbol_profile=profile,
                          scale_tgt=5000 if profile == 'standard' else 25000)
    scene.allow_exit = True
    comp = count_road_components(scene)
    def measure(sc):
        g = compute_independent_ground_truth(sc)
        report = check_all_topology(sc, baseline_road_comps=comp, ignore_initial_b_fids=None)
        return g.total_gt_overlap_px, {v.key for v in report.violations}
    first, initial = measure(scene)
    final = CartoV21Solver().solve(scene.clone()).final_scene
    fixes = repair(final)
    last, remaining = measure(final)
    gain = 100 * (first-last) / max(first, 1)
    result = dict(tile=tile, profile=profile, pair_reduction_pct=round(gain, 3),
                  initial=len(initial), resolved=len(initial-remaining), new=len(remaining-initial),
                  remaining=len(remaining), extra_moves=len(fixes['actions']),
                  labels_before=len(scene.labels), labels_after=sum(not l.dropped for l in final.labels))
    (out/'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf8')
    w,h = scene.width,scene.height
    card = Image.new('RGB',(2*w+72,h+128),'#102e38')
    dr = ImageDraw.Draw(card)
    def label(x,y,msg,size,color='white'):
        dr.text((x,y),msg,font=load_cjk_font(size),fill=color)
    for i,(sc,title) in enumerate([(scene,'01   Before'),(final,'02   After')]):
        x = 24+i*(w+24)
        label(x,18,title,26)
        img = render_rgb_scene(sc)
        card.paste(img,(x,68))
        label(x+18,81,tile.replace('_',' ').upper()+'    /    '+profile,16,'#21424b')
        count = len(remaining if i else initial)
        label(x+w-220,81,f'{count} rule violations',16,'#21424b')
    label(24,h+84,CREDIT,17,'#c3d8d8')
    label(w+48,h+82,f'Pair overlap reduction   {gain:.2f}%      /      New violations   {result["new"]}',20,'#90ebce')
    card.save(out/'comparison.png')
    print(json.dumps(result))
    print(out)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    tiles = json.loads((DATA/'manifest.json').read_bytes())['sources']
    parser.add_argument('--tile', choices=sorted(tiles), default='cn_shanghai_laoximen')
    parser.add_argument('--profile', choices=['standard','dense_symbol'], default='standard')
    parser.add_argument('--out',type=Path)
    args = parser.parse_args()
    dest = args.out or ROOT/'output'/(args.tile+'_'+args.profile)
    if dest.exists():
        parser.error('Choose a new directory with --out to preserve previous outputs.')
    run(args.tile,args.profile,dest)
