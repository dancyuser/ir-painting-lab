"""Probe fixed audit axes under perturbations of RAW and visible registration."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

import profiles
import rank_strokes
import consensus
import spectral
from ir_audit import describe, read


def raw_trials(root, items, n, seed, levels):
    rng = np.random.default_rng(seed)
    rows = [('base', 0, 0)]
    for kind in ('frame', 'bracket', 'projective'):
        for i in range(len(levels)):
            rows.extend((kind, i, j) for j in range(n))
    batch = [dict(t, mid=np.reshape(t['line'],(2,2)).mean(0), score=1., rgb=0., visible=0.) for _ in rows for t in items]
    shared = {}
    perspective_rng = np.random.default_rng([seed, 1])

    def perturb(coords, row, close):
        # Inverse sampling in mosaic coordinates before the native RAW transform.
        group = row['group']
        if group not in shared:
            shared[group] = rng.uniform(0, 2*np.pi, n)
        frame = rng.uniform(0, 2*np.pi, n)
        angles = np.array([(frame if k == 'frame' else shared[group])[j]
                           for k, i, j in rows])
        radii = np.array([levels[i][int(close)] if k != 'base' else 0
                          for k, i, j in rows])
        delta = 2.75 * radii[:, None] * np.stack([np.cos(angles), np.sin(angles)], 1)
        offsets = np.tile(np.repeat(delta, len(items), axis=0), (3, 1))
        result = coords + np.float32(offsets[:, None, None, None, :])
        # Jitter all four corners of the common grid independently per exposure.
        # Pair directions across levels. Interior displacements need not equal the corner radius.
        angles4 = perspective_rng.uniform(0, 2*np.pi, (n,4))
        unit = np.stack([np.cos(angles4), np.sin(angles4)], -1)
        grid = np.float32([[0,0],[2155,0],[2155,1693],[0,1693]])*2.75
        shape = (3,len(rows),len(items),17,3,3,2)
        src, dst = coords.reshape(shape), result.reshape(shape)
        for idx,(mode,i,j) in enumerate(rows):
            if mode == 'projective':
                H = cv.getPerspectiveTransform(grid, np.float32(grid+unit[j]*(2.75*radii[idx])))
                dst[:,idx] = profiles.project(src[:,idx], H)
        return result

    profiles.inspect(root, root/'geo', None, batch, perturb=perturb)
    for index, t in enumerate(batch):
        kind, i, j = rows[index//len(items)]
        rank_strokes.evaluate(t)
        strict = not t['flags']
        weak = bool(consensus.score(t)['weak'])
        yield dict(id=t['id'], mode=kind, level=i+1 if kind!='base' else 0, trial=j,
                   strict=int(strict), weak=int(weak), raw=int(strict or weak),
                   flags='+'.join(t['flags']), margin=t['margin'],
                   **{k:t[k][0] for k in ('85','L','R','F')})


def save_rows(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def candidates(root):
    items = json.loads((root/'report/audit.js').read_text().split('=',1)[1])['items']
    return [t for t in items if t['group']=='ir']


def rgb_trials(root, items, n, levels):
    out = root/'report'
    vis = read(out/'visible.png', 1)
    ir = read(out/'ir.png')
    stats = json.loads((out/'spectral.json').read_text())
    gray = cv.cvtColor(vis, cv.COLOR_BGR2GRAY)
    bad = spectral.dilate(np.uint8((gray>=249)|(cv.blur(gray,(25,25))<45)),3)
    dark = spectral.dilate(np.uint8((ir>=253)|(ir<8)),3)
    valid = (bad | dark)==0
    # Freeze the original fit and global percentiles to isolate registration.
    a = spectral.edge(ir,1.3)
    b = np.maximum.reduce([spectral.edge(c,stats['sigma']) for c in cv.split(vis)])
    a /= max(1,np.percentile(a[valid],90))
    b /= max(1,np.percentile(b[valid],90))
    near_a = spectral.dilate(a,stats['tolerance'])
    near_b = spectral.dilate(b,stats['tolerance'])
    risk = read(out/'risk.png')
    for t in items:
        line = np.array(t['line'],float)
        x,y = np.rint(line.reshape(2,2).mean(0)/2.75).astype(int)
        yy,xx = np.mgrid[y-20:y+21,x-20:x+21].astype('f')
        if min(x,y,ir.shape[1]-x,ir.shape[0]-y)<22+max(levels):
            raise ValueError('Axis too close to image boundary')
        roi = np.s_[y-20:y+21,x-20:x+21]
        for i,r in enumerate([0,*levels]):
            for j in range(n if r else 1):
                theta = 2*np.pi*j/n
                dx,dy = r*np.cos(theta),r*np.sin(theta)
                def shift(img):
                    return cv.remap(img,xx+float(dx),yy+float(dy),cv.INTER_LINEAR)
                ok = (dark[roi] | shift(bad))==0
                rgb,near = shift(b),shift(near_b)
                unique = (a[roi]>=1)&(near<.5)
                common = ((a[roi]>=1)&(near>=1))|((rgb>=1)&(near_a[roi]>=1))
                planes = {'unknown':np.uint8(~ok)*255,'risk':shift(risk),
                          'ir-only':np.uint8(unique&ok)*255,'common':np.uint8(common&ok)*255,
                          'vis-only':np.uint8((rgb>=1)&(near_a[roi]<.5)&ok)*255,
                          'gray':shift(gray)}
                v = describe(line-np.tile([x-20,y-20],2)*2.75,planes)
                group = ('dark' if v['unknown']>.25 else 'surface' if v['surface']>.25
                         else 'shared' if v['shared']>=.33 else 'ir' if v['ir']>=.33
                         else 'uncertain')
                if i==0 and 'group' in t and group!=t['group']:
                    raise ValueError('Baseline mismatch '+t['id'])
                yield dict(id=t['id'],level=i,trial=j,dx=dx,dy=dy,group=group,**v)


def summarize(items, raw, rgb):
    for item in items:
        name = item['id']
        result = dict(id=name)
        for i in (0,1,2):
            v = [t for t in rgb if t['id']==name and t['level']==i]
            fraction = sum(t['group']=='ir' for t in v)/len(v)
            result['rgb'+str(i)] = fraction
            for mode in (('frame','bracket','projective') if i else ('base',)):
                r = [t for t in raw if t['id']==name and t['mode']==mode and t['level']==i]
                result[mode+str(i)] = sum(t['raw'] for t in r)/len(r)
                result[mode+'_strict'+str(i)] = sum(t['strict'] for t in r)/len(r)
        yield result


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('--samples',type=int,default=64)
    p.add_argument('--seed',type=int,default=1701)
    p.add_argument('--general',nargs=2,type=float,required=True)
    p.add_argument('--close',nargs=2,type=float,required=True)
    p.add_argument('--rgb',nargs=2,type=float,required=True)
    args = p.parse_args()
    if args.samples<1 or any(not np.isfinite(x) or x<0 for x in args.general+args.close+args.rgb):
        p.error('Invalid sample count or displacement')
    cv.setNumThreads(4)
    items = candidates(args.root)
    if not items:
        p.error('No IR candidates')
    args.out.mkdir(parents=True,exist_ok=True)
    rgb = list(rgb_trials(args.root,items,args.samples,args.rgb))
    raw = list(raw_trials(args.root,items,args.samples,args.seed,list(zip(args.general,args.close))))
    save_rows(args.out/'raw.csv',raw)
    save_rows(args.out/'rgb.csv',rgb)
    save_rows(args.out/'summary.csv',list(summarize(items,raw,rgb)))
    (args.out/'settings.json').write_text(json.dumps(vars(args),default=str,indent=2))
