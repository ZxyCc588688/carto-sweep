"""Check release evidence without rerunning the solver or using a model."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from validation.reference import evidence, classify

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_bytes())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(compare=False):
    a = read(ROOT/'data/manifest.json')
    expected = read(ROOT/'records/summary.json')
    for group, count in [('known',18),('fresh',9)]:
        rows = []
        require(len(set(a[group])) == count, group)
        for tile in a[group]:
            sha = hashlib.sha256((ROOT/'data'/f'{tile}.json').read_bytes()).hexdigest()
            require(sha == a['sources'][tile]['sha256'], tile)
            for profile in ('standard','dense_symbol'):
                rel = Path(group)/f'{tile}_{profile}.json'
                r = read(ROOT/'records'/rel)
                require((r['tile'],r['profile'],r['sha256']) == (tile,profile,sha), rel)
                if compare:
                    new = read(ROOT/'output'/rel)
                    for key in ('base_seconds','extra_seconds'):
                        new.pop(key)
                    require(new == {k:v for k,v in r.items() if k not in ('base_seconds','extra_seconds')}, rel)
                for m in r['moves']:
                    ev = evidence(m,r)
                    for tol in (1e-8,1e-6):
                        require(classify(ev,tol)[0] == m['verdict'] == 'clear', rel)
                require(len(r['moves']) == r['baseline_moves'] + len(r['actions']), rel)
                require(not r['introduced'] and r['retention'] == 100, rel)
                rows.append(r)
        summary = expected[group]
        for arm in ('base','after'):
            for field in ('resolved','new','remaining','pair','union'):
                aggregate = mean if field in ('pair','union') else sum
                require(abs(aggregate(r[arm][field] for r in rows)-summary[arm][field]) < 1e-8, field)
        moves = sum(len(r['moves']) for r in rows)
        require(moves == summary['paths']['clear'], group)
        print(group,len(rows),'scenes,',moves,'moves, resolved',summary['base']['resolved'],'->',summary['after']['resolved'])
    print('PASS replay comparison' if compare else 'PASS archived evidence')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compare',action='store_true',help='Also compare fresh solver outputs, except timings')
    verify(parser.parse_args().compare)
