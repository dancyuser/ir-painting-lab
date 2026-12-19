"""Find and validate a cross-spectral homography without manually selected corners."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from compare import enhance, read, save


def describe(gray):
    sift=cv.SIFT_create(8000,contrastThreshold=.012)
    kp,d=sift.detectAndCompute(cv.GaussianBlur(enhance(gray),(0,0),2),None)
    if len(kp)<20:
        raise ValueError('Insufficient structure for automatic registration')
    return np.float32([k.pt for k in kp]),d


def estimate(color,ir):
    p,a=describe(cv.cvtColor(color,cv.COLOR_BGR2GRAY))
    q,b=describe(ir)
    bf=cv.BFMatcher()
    reverse=bf.match(b,a)
    pairs=[(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(a,b,k=2)
           if m.distance<.82*n.distance and reverse[m.trainIdx].trainIdx==m.queryIdx]
    if len(pairs)<20:
        raise ValueError('Too few mutual matches')
    i,j=np.array(pairs).T
    H,mask=cv.findHomography(p[i],q[j],cv.USAC_MAGSAC,5,maxIters=10000)
    if H is None or mask.sum()<20:
        raise ValueError('No consistent homography')
    ok=mask.ravel()>0
    x,y=p[i[ok]],q[j[ok]]
    span=cv.contourArea(cv.convexHull(y))/ir.size
    h,w=color.shape[:2]
    quad=cv.perspectiveTransform(np.float32([[[0,0],[w,0],[w,h],[0,h]]]),H)[0]
    if span<.12 or not cv.isContourConvex(quad) or not .6<cv.contourArea(quad,oriented=True)/ir.size<4:
        raise ValueError('Unreliable spatial extent or orientation')
    err=np.linalg.norm(cv.perspectiveTransform(x[None],H)[0]-y,axis=1)
    report=dict(matches=len(pairs),inliers=len(x),fraction=span,
                median_px=float(np.median(err)),p90_px=float(np.percentile(err,90)))
    return H,report


def run(visible,ir,out):
    color=read(visible,1)
    target=read(ir)
    H,report=estimate(color,target)
    out.mkdir(exist_ok=True,parents=True)
    result=cv.warpPerspective(color,H,target.shape[::-1])
    save(out/'visible.png',result)
    save(out/'check.jpg',cv.addWeighted(result,.5,cv.cvtColor(target,cv.COLOR_GRAY2BGR),.5,0))
    np.savetxt(out/'visible.txt',H)
    (out/'registration.json').write_text(json.dumps(report,indent=2))
    print(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('visible','ir','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
