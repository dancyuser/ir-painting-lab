"""Linear exposure fusion and local focus scoring for single-lamp brackets."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from compare import save
from register import SIZE


def preview(a):
    good=a[::5,::5]
    scale=np.percentile(good[good>0],99.85) if good.max()>0 else 1
    return np.uint8(255*np.sqrt(np.clip(a/scale,0,1)))


def focus(a):
    # Two-scale Tenengrad on log radiance reduces sensitivity to illumination.
    log=np.log(np.maximum(a,1))
    energies=[]
    for sigma in (1.4,3.5):
        smooth=cv.GaussianBlur(log,(0,0),sigma)
        energy=sum(cv.Sobel(smooth,cv.CV_32F,i,1-i)**2 for i in (0,1))
        energies.append(cv.resize(energy,(48,36),interpolation=cv.INTER_AREA))
    return np.sqrt(energies[0]/(energies[1]+.0001))


def accumulate(signal,weight,radiance,seconds,trust):
    signal+=radiance*trust
    weight+=seconds*trust


def merge(group,rows,geo,out,log):
    scale=2.75 if float(rows[0]['mm'])>=80 else 2.
    size=tuple(round(v*scale) for v in SIZE)
    shape=size[::-1]
    if len({(r['mm'],r['aperture'],r['iso']) for r in rows})!=1:
        raise ValueError('Mixed aperture, zoom or ISO: '+group)
    num=np.zeros(shape,'f')
    den=np.zeros(shape,'f')
    coverage=np.zeros(shape,'uint8')
    danger=np.zeros_like(coverage)
    cached=[]
    for r in rows:
        name=r['id']
        # Map native pixel centres into the half-resolution registration grid.
        H=np.diag([scale,scale,1])@np.load(geo/(name+'.npy'))@np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
        raw=np.load(out/'raw'/(name+'.npy'),mmap_mode='r')
        bad=cv.dilate(np.uint8(raw==65535),np.ones((3,3),'uint8'))
        a=cv.warpPerspective(raw,H,size)
        invalid=cv.warpPerspective(bad,H,size,flags=cv.INTER_NEAREST,borderValue=2)
        danger|=np.uint8(invalid==1)
        good=invalid==0
        coverage+=good
        a[~good]=0
        t=float(r['seconds'])
        quality=focus(a.astype('f')/(8*t))
        valid=cv.resize(np.float32(good),(48,36),interpolation=cv.INTER_AREA)>.98
        quality[~valid]=0
        cached.append((name,t,a,good,quality))
    best=np.maximum.reduce([v[-1] for v in cached])
    for name,t,a,good,quality in cached:
        ratio=np.divide(quality,best,out=np.ones_like(best),where=best>0)
        # Keep a small contribution in blurred cells to avoid holes at borders.
        trust=cv.resize(np.clip(ratio**4,.04,1),size,interpolation=cv.INTER_LINEAR)
        trust*=good
        accumulate(num,den,a,t,trust)
        useful=quality>0
        log.writerow([group,name,t,int(useful.sum()),round(float(np.median(quality[useful])),4),
                      int(((ratio<.8)&useful).sum()),int((~good).sum())])
        np.save(out/'focus'/(name+'.npy'),quality)
    del cached
    result=np.divide(num,den,out=np.zeros_like(num),where=den>0)/8
    np.save(out/(group+'.npy'),result)
    save(out/(group+'.jpg'),preview(result))
    save(out/(group+'-count.png'),coverage)
    save(out/(group+'-rescued.png'),np.uint8((danger>0)&(den>0))*255)
    print(group,len(rows),np.count_nonzero(danger),np.count_nonzero(danger&(den>0)),flush=True)


def run(frames,geo,out,brackets):
    (out/'focus').mkdir(exist_ok=True,parents=True)
    with frames.open() as f:
        table={r['id']:r for r in csv.DictReader(f) if r['status']=='ok' and r['source']=='NEF'}
    groups={}
    with brackets.open() as f:
        for g in csv.DictReader(f):
            key=g['group']
            if not key.isalnum() or key in groups:
                raise ValueError(key)
            groups[key]=[table.pop(f'DSC_{i:04d}') for i in range(int(g['first']),int(g['last'])+1)
                         if f'DSC_{i:04d}' in table]
            if not groups[key]:
                raise ValueError('No input for '+key)
    groups.update({k:[r] for k,r in table.items()})
    with (out/'quality.csv').open('w',newline='') as f:
        log=csv.writer(f)
        log.writerow('group id seconds blocks focus softer_blocks masked_pixels'.split())
        for group,rows in groups.items():
            merge(group,rows,geo,out,log)
            f.flush()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('frames','geo','out','brackets'):
        parser.add_argument(k,type=Path)
    run(**vars(parser.parse_args()))
