"""10–90% transition widths on natural edges in individual linear frames."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np


def widths(profiles,step=.25):
    left=np.median(profiles[:,:24],axis=1)
    right=np.median(profiles[:,-24:],axis=1)
    span=right-left
    normalized=(profiles-left[:,None])/np.where(span!=0,span,1)[:,None]
    n=normalized.shape[1]
    low=np.argmax(normalized>=.1,axis=1)
    high=n-1-np.argmax(normalized[:,::-1]<=.9,axis=1)
    good=(np.abs(span)>.25*np.maximum(left,right))&(np.minimum(left,right)>0)
    good&=(np.abs(normalized[:,:24])<.09).all(1)&(np.abs(normalized[:,-24:]-1)<.09).all(1)
    good&=(np.max(np.maximum.accumulate(normalized,axis=1)-normalized,axis=1)<.14)
    good&=(np.abs(np.argmax(normalized>=.5,axis=1)-n//2)*step<6)&(high>low)
    return np.where(good,(high-low+1)*step,np.nan)


def measure(raw,H,shape):
    # LSD only proposes positions. Sample the unsmoothed, full-size array.
    h,w=raw.shape
    small=cv.resize(raw,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
    view=np.uint8(np.clip(small*(220/max(np.percentile(small[::6,::6],99),1)),0,255))
    lines=cv.createLineSegmentDetector().detect(cv.GaussianBlur(view,(5,5),1))[0]
    if lines is None:
        return []
    lines=lines.reshape(-1,4)*2+.5
    d=lines[:,2:]-lines[:,:2]
    length=np.linalg.norm(d,axis=1)
    mid=(lines[:,2:]+lines[:,:2])/2
    uv=cv.perspectiveTransform(mid[None],H)[0]
    keep=(length>=60)&(mid>50).all(1)&(mid<[w-50,h-50]).all(1)
    keep&=(uv>80).all(1)&(uv<np.array(shape[::-1])-80).all(1)
    if not np.any(keep):
        return []
    xy=mid[keep]
    u=d[keep]/length[keep,None]
    normal=u[:,::-1]*[-1.,1.]
    points=xy[:,None,None,:]+u[:,None,None,:]*np.linspace(-21,21,15)[None,:,None,None]
    points=points+normal[:,None,None,:]*np.linspace(-18,18,145)[None,None,:,None]
    profiles=cv.remap(raw,points.reshape(len(xy),-1,2).astype('f'),None,cv.INTER_LINEAR)
    profiles=profiles.reshape(len(xy),15,145)
    out=[]
    for i,p in enumerate(profiles):
        if p.max()>=65000:
            continue
        values=widths(p.astype('f'))
        finite=values[np.isfinite(values)]
        if len(finite)<8 or np.ptp(np.percentile(finite,[25,75]))>2:
            continue
        center=np.array([xy[i],xy[i]+normal[i]],'f')
        a,b=cv.perspectiveTransform(center[None],H)[0]
        width=float(np.median(finite))
        out.append([*xy[i],*a,width,width*float(np.linalg.norm(b-a))])
    return out


def run(root,geo,out):
    out.mkdir(exist_ok=True,parents=True)
    shape=np.load(root/'mosaic.npy',mmap_mode='r').shape
    with (geo/'geometry.csv').open() as f:
        mm={r['id']:float(r['mm']) for r in csv.DictReader(f)}
    with (root/'quality.csv').open() as f,(out/'edge-widths.csv').open('w',newline='') as dest:
        writer=csv.writer(dest)
        writer.writerow('id mm x y mosaic_x mosaic_y px mosaic_px'.split())
        for row in csv.DictReader(f):
            name=row['id']
            H=np.diag([2.75,2.75,1])@np.load(geo/(name+'.npy'))@np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
            if mm[name]>=80:
                M=np.vstack([np.loadtxt(root/(row['group']+'-align.txt')),[0,0,1]])
                H=np.linalg.inv(M)@H
            rows=measure(np.load(root/'raw'/(name+'.npy'),mmap_mode='r'),H,shape)
            writer.writerows([[name,mm[name],*r] for r in rows])
            print(name,len(rows),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','geo','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
