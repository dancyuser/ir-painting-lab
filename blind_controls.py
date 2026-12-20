"""Paired sham axes and synthetic attenuation on a linear IR mosaic."""
import argparse
import csv
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np

from geometry_stress import candidates
from ir_audit import geometry, read

WIDTHS = (4, 9, 16)
DEPTHS = (3, 7, 14)
HALF = 96


def trough(shape, line, width):
    """Unit Gaussian cross-section, 48 px core and cosine end taper."""
    center, tangent, normal = geometry(np.asarray(line, float))
    y, x = np.indices(shape, dtype='f')
    x -= center[0]
    y -= center[1]
    along = abs(x*tangent[0]+y*tangent[1])
    across = x*normal[0]+y*normal[1]
    end = np.clip((along-24)/10, 0, 1)
    return np.float32(np.cos(end*np.pi/2)**2 * np.exp(-4*np.log(2)*(across/width)**2))


def locations(valid, centers, index, n, seed):
    """Sample without consulting the detector or image brightness."""
    rng = np.random.default_rng([seed, index])
    h,w = valid.shape
    chosen = []
    for _ in range(5000):
        angle = rng.uniform(0,2*np.pi)
        radius = np.sqrt(rng.uniform(96**2,260**2))
        xy = np.rint(centers[index]+radius*np.array([np.cos(angle),np.sin(angle)])).astype(int)
        x,y = xy
        if min(x,y,w-x,h-y) < HALF:
            continue
        if np.min(np.linalg.norm(centers-xy,axis=1)) < 80:
            continue
        if chosen and np.min(np.linalg.norm(chosen-xy,axis=1)) < 48:
            continue
        if not valid[y-48:y+49,x-48:x+49].all():
            continue
        chosen.append(xy)
        if len(chosen)==n:
            return chosen
    raise ValueError('Insufficient nearby coverage for controls, index '+str(index))


def aggregate(sham, injections):
    def counts(rows):
        return dict(trials=len(rows),present_before=sum(t['before'] for t in rows),
                    present_after=sum(t['after'] for t in rows),
                    gained=sum(t['after'] and not t['before'] for t in rows),
                    lost=sum(t['before'] and not t['after'] for t in rows))
    by_id = []
    for key in dict.fromkeys(t['id'] for t in sham):
        sites = [t for t in sham if t['id']==key]
        by_id.append(dict(id=key,sites=len(sites),sham_hits=sum(t['hit'] for t in sites),
                          **counts([t for t in injections if t['id']==key])))
    by_level = [dict(width_px=w,depth_pct=d,**counts(
        [t for t in injections if t['width_px']==w and t['depth_pct']==d]))
        for w in WIDTHS for d in DEPTHS]
    return by_id,by_level


def write(path, rows):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root,out,seed=1701,sites=24,paired=8):
    import blind_strokes as detector
    if not 1<=paired<=sites:
        raise ValueError('Require at least one paired site, no more than total sites')
    cv.setNumThreads(1)
    out.mkdir(exist_ok=True,parents=True)
    items = candidates(root)
    mosaic = np.load(root/'mosaic.npy',mmap_mode='r')
    valid = (read(root/'coverage.png')>=3)&(read(root/'global-only.png')==0)
    centers = np.array([np.reshape(t['line'],(2,2)).mean(axis=0) for t in items])
    sham, injections = [], []
    for index,t in enumerate(items):
        _,u,_ = geometry(np.array(t['line'],float))
        line = HALF+np.concatenate([-24*u,24*u])
        models = {w:trough((HALF*2,HALF*2),line,w) for w in WIDTHS}
        for site,(x,y) in enumerate(locations(valid,centers,index,sites,seed)):
            box = np.s_[y-HALF:y+HALF,x-HALF:x+HALF]
            base = np.array(mosaic[box],dtype='f',copy=True)
            mask = valid[box].copy()
            def probe(img):
                found = detector.matching(detector.detect(img,mask),line)
                return int(len(found)>0),float(found[0,5]) if len(found) else None
            before,score = probe(base.copy())
            info = dict(id=t['id'],site=site,x=x,y=y,angle_deg=float(np.rad2deg(np.arctan2(*u[::-1]))))
            sham.append(dict(**info,hit=before,score=score))
            if site>=paired:
                continue
            for width,model in models.items():
                for pct in DEPTHS:
                    after,value = probe(base * (1-model*(pct/100)))
                    injections.append(dict(**info,width_px=width,depth_pct=pct,
                                           before=before,after=after,score_before=score,score_after=value))
        print(t['id'],len(sham),len(injections),flush=True)
    by_id, by_level = aggregate(sham,injections)
    for name,rows in [('sham',sham),('injections',injections),('by_id',by_id),('by_level',by_level)]:
        write(out/(name+'.csv'),rows)
    digest = hashlib.sha256(Path(detector.__file__).read_bytes()).hexdigest()
    (out/'settings.txt').write_text(f'seed={seed} sites={sites} paired={paired} detector_sha256={digest}\n')


def sham_raw(root,out):
    """Verify all matching axes at existing sham sites on unmodified RAW frames."""
    import blind_strokes as detector
    import profiles
    import rank_strokes
    import consensus
    cv.setNumThreads(3)
    digest = hashlib.sha256(Path(detector.__file__).read_bytes()).hexdigest()
    if 'detector_sha256='+digest not in (out/'settings.txt').read_text():
        raise ValueError('Detector changed since original sham search')
    with (out/'sham.csv').open(encoding='utf-8-sig') as f:
        rows = list(csv.DictReader(f))
    mosaic = np.load(root/'mosaic.npy',mmap_mode='r')
    valid = (read(root/'coverage.png')>=3)&(read(root/'global-only.png')==0)
    selected = []
    for s in rows:
        s.update(axes=0,strict=0,weak=0,raw=0)
        if not int(s['hit']):
            continue
        x,y = int(s['x']),int(s['y'])
        box = np.s_[y-HALF:y+HALF,x-HALF:x+HALF]
        theta = np.deg2rad(float(s['angle_deg']))
        u = np.array([np.cos(theta),np.sin(theta)])
        line = HALF+np.concatenate([-24*u,24*u])
        found = detector.matching(detector.detect(mosaic[box].copy(),valid[box]),line)
        if not len(found) or not np.isclose(found[0,5],float(s['score'])):
            raise ValueError('Sham hit mismatch '+str(s))
        s['axes'] = len(found)
        for p in found:
            axis = p[:4]+np.tile([x-HALF,y-HALF],2)
            selected.append(dict(id=s['id'],line=axis,mid=axis.reshape(2,2).mean(0),
                                 r=p[4],score=p[5],rgb=0.,visible=0.,site_row=s))
    if selected:
        profiles.inspect(root,root/'geo',None,selected)
    for t in selected:
        rank_strokes.evaluate(t)
        s = t['site_row']
        s['strict'] |= int(not t['flags'])
        s['weak'] |= int(consensus.score(t)['weak'])
        s['raw'] = s['strict'] | s['weak']
    write(out/'sham_raw.csv',rows)
    for name in [*dict.fromkeys(t['id'] for t in rows),None]:
        group = [t for t in rows if name is None or name==t['id']]
        print(name or 'total',len(group),{k:sum(int(t[k]) for t in group)
              for k in ('hit','axes','strict','weak','raw')})



if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seed',type=int,default=1701)
    parser.add_argument('--sites',type=int,default=24)
    parser.add_argument('--paired',type=int,default=8)
    parser.add_argument('--sham-raw',action='store_true',help='Verify saved sham hits only')
    args = vars(parser.parse_args())
    if args.pop('sham_raw'):
        sham_raw(args['root'],args['out'])
    else:
        run(**args)
