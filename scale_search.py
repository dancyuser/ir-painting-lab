"""Four independent proposal budgets. Re-check positions against the same raw evidence."""
import argparse
import csv
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import profiles
from rank_strokes import visible_check, evaluate
from consensus import score
from recovery import read,match

SCALES=((3,1),(6,3),(11,5),(18,9))


def response(block,r,k):
    avg=cv.blur(block,(24,k))
    valley=np.minimum(avg[30-r:990-r],avg[30+r:990+r])-avg[30:990]
    return np.minimum(valley[:,18:978],valley[:,42:1002])


def proposals(img,valid,budget=1950):
    h,w=img.shape
    src=np.log(np.maximum(img,1))
    pool={r:[] for r,_ in SCALES}
    for y in range(0,h,640):
        for x in range(0,w,640):
            center=(x+320,y+320)
            # Estimate a local noise floor on high-frequency residuals.
            tile=src[y:y+640,x:x+640]
            mad=np.median(abs(tile-cv.GaussianBlur(tile,(5,5),1)))
            for deg in np.arange(0,180,7.5):
                M=cv.getRotationMatrix2D(center,deg,1)
                M[:,2]+=np.array([510,510])-center
                patch=cv.warpAffine(src,M,(1020,1020),borderMode=cv.BORDER_REFLECT)
                for r,k in SCALES:
                    s=response(patch,r,k)
                    floor=max(.004,3*1.4826*mad/np.sqrt(24*k))
                    # Top response per rotated 40px cell before spatial suppression.
                    cells=s.reshape(24,40,24,40)
                    peaks=cells.max(axis=(1,3))
                    iy,ix=np.where(peaks>=floor)
                    if not len(ix):
                        continue
                    idx=cells[iy,:,ix,:].reshape(-1,1600).argmax(1)
                    pts=np.stack([ix*40+idx%40,iy*40+idx//40],axis=1)
                    xy=np.rint((pts-480)@M[:,:2]+center).astype(int)
                    keep=(np.abs(xy-center)<=320).all(1)&(xy>120).all(1)&(xy<[w-120,h-120]).all(1)
                    for j in np.flatnonzero(keep):
                        px,py=xy[j]
                        if valid[py,px]:
                            pool[r].append((float(peaks[iy[j],ix[j]]/floor),int(px),int(py),float(deg)))
        print('scanned',y,flush=True)
    selected=[]
    for r,peaks in pool.items():
        used=np.zeros((h,w),'uint8')
        count=0
        for value,x,y,deg in sorted(peaks,reverse=True):
            if used[y,x]:
                continue
            t=np.deg2rad(deg)
            mid=np.array([x,y])
            v=24*np.array([np.cos(t),np.sin(t)])
            line=np.r_[mid-v,mid+v]
            if not profiles.extract(valid,profiles.samples(line[None],np.array([r]))).all():
                continue
            cv.circle(used,(x,y),40,1,-1)
            selected.append(dict(line=line.tolist(),mid=[x,y],r=r,score=value,edge=None))
            count+=1
            if count>=budget:
                break
        print('scale',r,count,flush=True)
    return selected


def run(root,geo,v4,bench,out,test):
    dest=out/('injected' if test else 'real')
    dest.mkdir(parents=True,exist_ok=True)
    src=bench if test else root
    valid=np.uint8((profiles.read(root/'global-only.png')==0)&(profiles.read(root/'coverage.png')>=3))
    items=proposals(np.load(src/'mosaic.npy',mmap_mode='r'),valid)
    if not items:
        raise ValueError('Empty search')
    vis=profiles.read(v4/'visible-mask.png')
    lines=np.float32([item['line'] for item in items])
    radii=np.float32([item['r'] for item in items])
    coords=profiles.samples(lines,radii)[:,:,1,1]/2.75
    occ=(profiles.extract(vis,coords)>.42*255).mean(1)
    for i,(a,rgb) in enumerate(zip(items,visible_check(items,profiles.read(root/'visible.png',1)))):
        a.update(id=i+1,visible=float(occ[i]),rgb=float(rgb))
    (dest/'seeds.json').write_text(json.dumps(items))
    profiles.inspect(root,geo,dest,items,np.load(bench/'mask.npy') if test else None)
    lines=[]
    for a in items:
        evaluate(a)
        vote=score(a)
        lines.append([a['id'],*a['line'],a['r'],a['score'],','.join(a['flags']),vote['weak'],vote['score']])
    with (dest/'regions.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('id x1 y1 x2 y2 radius strength flags weak consensus'.split())
        writer.writerows(lines)


def compare(bench,out,actual=None):
    t=read(bench/'truth.csv')
    groups=[read((actual or out/'real')/'regions.csv'),read(out/'injected'/'regions.csv')]
    with (out/'scale-test.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('radius stage real_count trial_count control recovered'.split())
        for radius in [3,6,11,18,0]:
            for stage in ['found','strict','extended']:
                rows=[[r for r in group if (not radius or int(r['radius'])==radius) and
                       (stage=='found' or not r['flags'] or (stage=='extended' and int(r['weak'])))] for group in groups]
                a,b=[np.array([m[0] for m in match(t,row)],bool) for row in rows]
                result=[radius,stage,len(rows[0]),len(rows[1]),sum(a),sum(b&~a)]
                print(*result)
                w.writerow(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','geo','v4','bench','out'):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    cv.setNumThreads(3)
    for test in (False,True):
        run(**vars(args),test=test)
    compare(args.bench,args.out)
