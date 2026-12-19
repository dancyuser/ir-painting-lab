"""Blend registered detail brackets at the sampling pitch of the longest lens."""
import argparse
import csv
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from hdr_series import preview, save
from compare import read


def feature_image(a):
    b=cv.resize(a,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)
    residual=cv.GaussianBlur(b,(0,0),1.4)-cv.blur(b,(39,39))
    scale=cv.sqrt(cv.blur(residual**2,(71,71))+4)
    return np.clip(residual/scale,-2,2)


def correction(base,a):
    # Residual after the global SIFT warp. Reject any large motion or loss of agreement.
    ref,mov=feature_image(base),feature_image(a)
    valid=cv.erode(np.uint8((ref!=0)&(mov!=0)),np.ones((9,9),'uint8'))
    h,w=ref.shape
    valid*=cv.resize(np.uint8((base>0)&(a>0)),(w,h))
    valid=cv.erode(valid,np.ones((101,101),'uint8'))
    identity=np.eye(2,3,dtype='f')
    if valid.mean()<.12:
        return identity,0,0
    before=cv.computeECC(ref,mov,valid)
    try:
        _,M=cv.findTransformECC(ref,mov,identity.copy(),cv.MOTION_AFFINE,
                                (3,40,.00005),valid,5)
    except cv.error:
        return identity,before,before
    points=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
    delta=np.linalg.norm(cv.transform(points,M)-points,axis=2).max()
    after=cv.computeECC(ref,cv.warpAffine(mov,M,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP),valid)
    if delta>30 or after<=before:
        return identity,before,before
    M[:,2]*=2
    return M,before,after


def feather(mask):
    return np.minimum(cv.distanceTransform(mask.astype('uint8'),cv.DIST_L2,3)/240,1)


def assemble(out,tiles):
    with (out/'quality.csv').open() as f:
        rows=list(csv.DictReader(f))
    scores=[]
    for tile in tiles:
        grids=[np.load(out/'focus'/(r['id']+'.npy')) for r in rows if r['group']==tile]
        scores.append(np.maximum.reduce(grids))
    best=np.maximum.reduce(scores)
    anchor=tiles[np.argmax([np.count_nonzero(s) for s in scores])]
    base=np.load(out/(anchor+'.npy'),mmap_mode='r')
    rows_out=[]
    for idx,tile in enumerate(tiles):
        a=np.load(out/(tile+'.npy'),mmap_mode='r')
        if idx==0:
            total=np.zeros_like(a,dtype='f')
            den=total.copy()
            peak=total.copy()
            source=np.zeros(a.shape,'uint8')
            count=source.copy()
        if a.shape!=total.shape:
            raise ValueError('Do not mix long and short focal lengths')
        valid=read(out/(tile+'-count.png'))
        M,before,after=correction(base,a) if tile!=anchor else (np.eye(2,3),1.,1.)
        np.savetxt(out/(tile+'-align.txt'),M)
        if tile!=anchor:
            a=cv.warpAffine(a,M,a.shape[::-1],flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            valid=cv.warpAffine(valid,M,a.shape[::-1],flags=cv.INTER_NEAREST|cv.WARP_INVERSE_MAP)
            save(out/(tile+'-aligned.jpg'),preview(a))
        count+=valid
        overlap=(den>.1)&(valid>0)
        # Scalar overlap compensation only. No synthetic shading field.
        if overlap.any():
            ref=(total[::8,::8]/np.maximum(den[::8,::8],1e-6))
            sub=a[::8,::8]
            use=overlap[::8,::8]&(sub>5)&(ref>5)
            gain=float(np.median(ref[use]/sub[use])) if use.any() else 1.
            if not .5<=gain<=2:
                raise ValueError('Check illumination and exposure for '+tile)
        else:
            gain=1.
        ratio=np.divide(scores[idx],best,out=np.ones_like(best),where=best>0)
        # In incomplete boundary cells the local score is unknown.
        ratio[scores[idx]==0]=1
        weight=feather(valid>0)*cv.resize(np.clip(ratio**4,.04,1),a.shape[::-1])
        total+=weight*a*gain
        den+=weight
        source[weight>peak]=idx+1
        np.maximum(peak,weight,out=peak)
        rows_out.append([idx+1,tile,gain,int(overlap.sum()),before,after])
    # The second warp may expose a narrow strip at the edge of the reference
    # canvas. Retain original global alignment there and record its footprint.
    original=den==0
    for idx,tile in enumerate(tiles):
        if not original.any():
            break
        available=read(out/(tile+'-count.png'))
        take=original&(available>0)
        a=np.load(out/(tile+'.npy'),mmap_mode='r')
        total[take]+=a[take]*rows_out[idx][2]*available[take]
        den[take]+=available[take]
        count[take]+=available[take]
        source[take]=0
    save(out/'global-only.png',np.uint8(original&(den>0))*255)
    result=total/np.maximum(den,1e-8)
    np.save(out/'mosaic.npy',result)
    save(out/'mosaic.tif',result)
    save(out/'mosaic.png',preview(result))
    save(out/'mosaic-detail.jpg',cv.createCLAHE(1.7,(32,24)).apply(preview(result)))
    save(out/'overview.jpg',cv.resize(preview(result),(1024,805),interpolation=cv.INTER_AREA))
    save(out/'coverage.png',count)
    save(out/'dominant.png',source)
    with (out/'tiles.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['index','group','gain','overlap_px','before','after'])
        w.writerows(rows_out)
    print(result.shape,rows_out, np.percentile(count,[0,10,50,100]),int((den==0).sum()))
    if set(tiles)=={'tileA','tileB','tileC','tileD'}:
        shutil.copyfile(Path(__file__).with_name('raw-view.html'),out/'index.html')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    p.add_argument('tiles',nargs='+')
    assemble(**vars(p.parse_args()))
