"""Leave-one-frame-out subpixel resampling experiment on 85mm brackets."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import cv2 as cv
import numpy as np


def drizzle(images, offsets, size=2):
    # Narrow bilinear drop on a finer lattice. No inpainting of holes.
    h,w=images[0].shape
    y,x=np.indices((h,w),dtype='f')
    acc=np.zeros((size*h,size*w),'f')
    weight=np.zeros_like(acc)
    for image,(dx,dy) in zip(images,offsets):
        u=(x-dx)*size
        v=(y-dy)*size
        i,j=np.floor(u).astype(int),np.floor(v).astype(int)
        for ox in (0,1):
            for oy in (0,1):
                k,l=i+ox,j+oy
                inside=(k>=0)&(k<size*w)&(l>=0)&(l<size*h)
                a=((1-abs(u-k))*(1-abs(v-l)))[inside]
                idx=(l[inside],k[inside])
                acc[idx]+=a*image[inside]
                weight[idx]+=a
    return np.divide(acc,weight,out=np.zeros_like(acc),where=weight>0),weight


def patch(images):
    smooth=[cv.GaussianBlur(a,(0,0),1.3) for a in images]
    if min(x.std() for x in smooth)<.035:
        return []
    offsets=[(0.,0.)]
    quality=[]
    for a in smooth[1:]:
        try:
            corr,M=cv.findTransformECC(smooth[0],a,np.eye(2,3,dtype='f'),
                    cv.MOTION_TRANSLATION,(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,35,.0001))
        except cv.error:
            return []
        if corr<.96 or abs(M[:,2]).max()>5:
            return []
        offsets.append(tuple(M[:,2]))
        quality.append(corr)
    cells={tuple(np.floor((np.array(pt)%1)*2).astype(int)) for pt in offsets}
    data=[]
    y,x=np.indices(images[0].shape,dtype='f')
    crop=np.s_[12:-12,12:-12]
    for test,(dx,dy) in enumerate(offsets):
        stack=[a for i,a in enumerate(images) if i!=test]
        shifts=[s for i,s in enumerate(offsets) if i!=test]
        avg=np.mean([cv.remap(a,x+u-dx,y+v-dy,cv.INTER_LINEAR) for a,(u,v) in zip(stack,shifts)],axis=0)
        high,w=drizzle(stack,shifts)
        valid=cv.remap(np.float32(w>.0001),2*(x-dx),2*(y-dy),cv.INTER_LINEAR)[crop]>.999
        high=cv.remap(high,2*(x-dx),2*(y-dy),cv.INTER_LINEAR)
        def err(a):
            return float(np.mean(abs(a[crop]-images[test][crop])[valid])) if valid.any() else None
        data.append([test,min(quality,default=1),len(cells),valid.mean(),err(avg),err(high),*offsets[test]])
    return data


def run(root,geo,out):
    out.mkdir(exist_ok=True,parents=True)
    groups=defaultdict(list)
    with (root/'quality.csv').open() as f:
        for r in csv.DictReader(f):
            if r['group'].startswith('tile'):
                groups[r['group']].append(r['id'])
    with (out/'sampling.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('group x y frame corr phases support normal_mae drizzle_mae dx dy'.split())
        for group,names in groups.items():
            raws=[np.load(root/'raw'/(n+'.npy'),mmap_mode='r') for n in names]
            # Relative raw-coordinate homographies. Preserve native phase (only round patch centres).
            half=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
            H=[np.load(geo/(n+'.npy'))@half for n in names]
            count=0
            for y in range(450,3800,490):
                for x in range(500,5700,610):
                    q=H[0]@[x,y,1]
                    if not (80<q[0]/q[2]<2076 and 80<q[1]/q[2]<1614):
                        continue
                    images=[]
                    for a,h in zip(raws,H):
                        u,v,z=np.linalg.solve(h,q)
                        i,j=round(u/z),round(v/z)
                        tile=a[j-96:j+96,i-96:i+96]
                        if tile.shape!=(192,192) or tile.max()>=65535 or tile.mean()<10:
                            break
                        images.append(np.float32(tile/tile.mean()))
                    if len(images)!=len(names):
                        continue
                    for idx,*metrics in patch(images):
                        writer.writerow([group,x,y,names[idx],*metrics])
                        count+=1
            print(group,count,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
