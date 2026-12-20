"""Blind local rediscovery of audit axes in resampled RAW mosaics."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np

import blind_strokes
import consensus
import profiles
import rank_strokes
from geometry_stress import candidates, save_rows, rgb_trials
from resample_mosaic import Bank


def geometry(groups, tiles, settings):
    # Reproduce geometry_stress.raw_trials' paired offsets, including RNG order.
    seed, n = settings['seed'], settings['samples']
    rand = np.random.default_rng(seed)
    proj = np.random.default_rng([seed,1])
    grid = np.float32([[0,0],[2155,0],[2155,1693],[0,1693]])*2.75
    shifts = {}
    for group, ids in groups.items():
        common = rand.uniform(0,2*np.pi,n)
        for name in ids:
            frame = rand.uniform(0,2*np.pi,n)
            angles = proj.uniform(0,2*np.pi,(n,4))
            units = np.stack([np.cos(angles),np.sin(angles)],-1)
            for level, amp in enumerate(settings['close' if group in tiles else 'general'],1):
                r = 2.75*amp
                for j in range(n):
                    for mode, seq in [('frame',frame),('bracket',common)]:
                        v = seq[j]
                        shifts.setdefault(f'{mode}_{level}_{j}',{})[name] = r*np.array([np.cos(v),np.sin(v)])
                    H = cv.getPerspectiveTransform(grid,np.float32(grid+r*units[j]))
                    shifts.setdefault(f'projective_{level}_{j}',{})[name] = H
    return shifts


def box(line):
    mid = np.reshape(line,(2,2)).mean(0)
    return (*map(int, np.floor(mid/32)*32-80),192,192)


def run_search(bank, items, plans, shifts, out, workers):
    tasks = [(i,k) for k in plans for i in range(len(items))]
    def probe(task):
        i,k = task
        x,y,w,h = bank.boxes[i]
        image,coverage = bank.render(i,plans[k],shifts.get(k))
        valid = coverage>=3
        found = blind_strokes.detect(image,valid) if valid.any() else np.empty((0,6))
        found[:,:4] += [x,y,x,y]
        hits = blind_strokes.matching(found,items[i]['line'])
        # Retain all scales for independent RAW screening, never the input axis.
        return dict(id=items[i]['id'],plan=k,coverage=float(valid.mean()),count=len(found),
                    hits=hits.tolist())
    with ThreadPoolExecutor(max_workers=workers) as pool, (out/'search.jsonl').open('w') as f:
        for i,t in enumerate(pool.map(probe,tasks)):
            f.write(json.dumps(t)+'\n')
            if i%220==0:
                f.flush()
                print(i,len(tasks),flush=True)


def apply_shifts(coords, names, shifts, frame):
    """Project all three profiles through the same inverse warp as the mosaic."""
    result = coords.copy()
    blocks = result.reshape(3,len(names),-1,2)
    for i, key in enumerate(names):
        if key not in shifts:
            continue
        H = shifts[key][frame]
        if H.shape == (3,3):
            blocks[:,i] = profiles.project(blocks[:,i],H)
        else:
            blocks[:,i] += np.float32(H)
    return result


def score_batch(root, entries, plans, shifts):
    names = [t['plan'] for t in entries]
    def perturb(coords,row,close):
        return apply_shifts(coords,names,shifts,row['id'])
    profiles.inspect(root,root/'geo',None,entries,perturb=perturb)
    for t in entries:
        plan = plans[t['plan']]
        # Multiplicities affect reconstruction only. One NEF cannot count as
        # multiple independent confirmations in the evidence test.
        t['frames'] = [r for r in t['frames'] if plan[r[0]]>0]
        rank_strokes.evaluate(t)
        t['strict'] = int(not t['flags'])
        t['weak'] = int(consensus.score(t)['weak'])
        t['raw'] = max(t['strict'], t['weak'])
        t.pop('frames')


def entry(key, label, hit):
    return dict(id=label,plan=key,line=hit[:4],mid=np.reshape(hit[:4],(2,2)).mean(0),
                r=hit[4],score=hit[5],rgb=0.,visible=0.)


def validate(root,out,plans,shifts,items):
    rows = [json.loads(x) for x in (out/'search.jsonl').read_text().splitlines()]
    expected = [(k,t['id']) for k in plans for t in items]
    if [(t['plan'],t['id']) for t in rows]!=expected:
        raise ValueError('Search incomplete or inconsistent')
    results = []
    for row in rows:
        row['matches'] = [entry(row['plan'],row['id'],h) for h in row['hits']]
        results.extend(row['matches'])
    print('RAW profiles',len(results),flush=True)
    for i in range(0,len(results),7000):
        score_batch(root,results[i:i+7000],plans,shifts)
        print(i+len(results[i:i+7000]),flush=True)
    report = []
    for row in rows:
        hits = row['matches']
        best = max(hits,key=lambda t:(t['raw'],t['strict'],t['score']),default={})
        report.append(dict(id=row['id'],plan=row['plan'],coverage=row['coverage'],
                           proposals=row['count'],matched=int(bool(hits)),axes=len(hits),
                           first_raw=hits[0]['raw'] if hits else 0,raw=best.get('raw',0),
                           strict=best.get('strict',0),radius=best.get('r',''),
                           line=json.dumps(best.get('line',[])),flags=','.join(best.get('flags',[]))))
    save_rows(out/'results.csv',report)


def compare_rgb(root, out, cfg):
    # A different RGB warp leaves the IR proposals unchanged.
    with (out/'results.csv').open(encoding='utf-8-sig') as f:
        base = [r for r in csv.DictReader(f) if r['plan']=='base']
    selected = [dict(id=r['id'],line=json.loads(r['line'])) for r in base if int(r['raw'])]
    if selected:
        save_rows(out/'rgb.csv',list(rgb_trials(root,selected,cfg['samples'],cfg['rgb'])))


def reference_check(root, out, plans, shifts, items):
    rows = [entry(k,t['id'],[*t['line'],t['r'],1.]) for k in plans for t in items]
    for i in range(0,len(rows),7000):
        score_batch(root,rows[i:i+7000],plans,shifts)
    save_rows(out/'fixed.csv',[{k:t[k] for k in ('id','plan','strict','weak','raw')} for t in rows])


def full_check(root, out, items, plans, filename=None):
    if filename is None:
        coverage = profiles.read(root/'coverage.png')
        valid = (coverage>=3)&(profiles.read(root/'global-only.png')==0)
        proposals = blind_strokes.detect_full(np.load(root/'mosaic.npy',mmap_mode='r'),valid)
        np.save(out/'field.npy',proposals)
    else:
        proposals = np.load(filename)
    matches = {t['id']:[entry('base',t['id'],h) for h in blind_strokes.matching(proposals,t['line'])]
               for t in items}
    rows = [r for batch in matches.values() for r in batch]
    if rows:
        score_batch(root,rows,plans,{})
    save_rows(out/'field.csv',[dict(id=k,matched=len(v),raw=sum(r['raw'] for r in v),
                                   strict=sum(r['strict'] for r in v)) for k,v in matches.items()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('settings',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--workers',type=int,default=3)
    p.add_argument('--legacy-perspective',action='store_true',help='Also replay the earlier unscaled corner displacements')
    args = p.parse_args()
    cv.setNumThreads(1)
    items = candidates(args.root)
    cfg = json.loads(args.settings.read_text())
    bank = Bank(args.root,[box(t['line']) for t in items])
    plans = bank.plans(n=cfg['samples'],seed=cfg['seed'])
    shifts = geometry(bank.groups,bank.tiles,cfg)
    plans.update(dict.fromkeys(shifts,plans['base']))
    args.out.mkdir(exist_ok=True,parents=True)
    if not items:
        p.error('No IR candidates')
    full_check(args.root,args.out,items,plans)
    print('starting',len(plans),len(items),flush=True)
    run_search(bank,items,plans,shifts,args.out,args.workers)
    validate(args.root,args.out,plans,shifts,items)
    compare_rgb(args.root,args.out,cfg)
    reference_check(args.root,args.out,plans,shifts,items)
    if args.legacy_perspective:
        old = args.out/'legacy'
        old.mkdir(exist_ok=True)
        for axis in ('general','close'):
            cfg[axis] = [x/2.75 for x in cfg[axis]]
        legacy = {k:v for k,v in geometry(bank.groups,bank.tiles,cfg).items()
                  if k.startswith('projective_')}
        subset = dict.fromkeys(legacy,plans['base'])
        run_search(bank,items,subset,legacy,old,args.workers)
        validate(args.root,old,subset,legacy,items)


if __name__=='__main__':
    main()
