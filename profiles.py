"""Propose straight portions of dark strokes and compare fixed profiles in every exposure."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from compare import read,save


def edges(path):
    return read(path,cv.IMREAD_UNCHANGED).astype('f')/65535


def samples(lines,radius,shift=0):
    """N lines x 17 points x 3 bands x 3 transverse samples x (x,y)."""
    a,b=lines[:,:2],lines[:,2:]
    along=b-a
    normal=along[:,::-1]*[-1.,1.]/np.linalg.norm(along,axis=1)[:,None]
    base=a[:,None,:]+along[:,None,:]*np.linspace(.05,.95,17)[None,:,None]
    offsets=np.arange(-1,2)[:,None]+np.array([-.18,0,.18])+shift
    delta=normal*radius[:,None]
    return np.float32(base[:,:,None,None,:]+delta[:,None,None,None,:]*offsets[None,None,:,:,None])


def project(coords,H):
    return cv.perspectiveTransform(coords.reshape(1,-1,2),H).reshape(coords.shape)


def extract(img,coords):
    sampled=cv.remap(img,coords.reshape(len(coords),-1,2),None,cv.INTER_LINEAR,
                     borderMode=cv.BORDER_CONSTANT,borderValue=0)
    return sampled.reshape(coords.shape[:-1])


def contrast(vals):
    # Both flanks must be brighter than the centre. A step edge is insufficient.
    means=vals.mean(axis=-1,dtype='f')
    side=np.minimum(means[:,:,0],means[:,:,2])
    profile=(side-means[:,:,1])/np.maximum(side,1)
    return np.median(profile,axis=1),np.mean(profile>.025,axis=1)


def propose(root,out):
    ir=read(out/'ir.png')
    h,w=ir.shape
    net=edges(out/'ir-full-edges.png')
    half=cv.resize(edges(out/'ir-half-edges.png'),(w,h))
    agreement=np.sqrt(net*half)
    save(out/'agreement.png',np.uint8(agreement*255))
    visible=read(root/'visible.png',1)
    rgb=edges(out/'rgb-edges.png')
    gray=cv.cvtColor(visible,cv.COLOR_BGR2GRAY)
    bright=cv.morphologyEx(gray,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(19,19)))
    obstruction=cv.dilate(np.maximum(rgb,bright.astype('f')/95),np.ones((9,9),'uint8'))
    save(out/'visible-mask.png',np.uint8(np.minimum(obstruction,1)*255))
    valid=(read(root/'global-only.png')==0)&(read(root/'coverage.png')>=3)
    linear=cv.GaussianBlur(np.load(root/'mosaic.npy',mmap_mode='r'),(0,0),2.2)
    detector=cv.createLineSegmentDetector(cv.LSD_REFINE_STD)
    segments=detector.detect(cv.GaussianBlur(ir,(0,0),1.6))[0]
    if segments is None:
        raise ValueError('No line segments')
    lines=segments.reshape(-1,4)
    length=np.linalg.norm(lines[:,:2]-lines[:,2:],axis=1)
    lines=lines[length>=45]
    if not len(lines):
        raise ValueError('No long segments')
    length=np.linalg.norm(lines[:,:2]-lines[:,2:],axis=1)
    d=lines[:,2:]-lines[:,:2]
    normal=d[:,::-1]*np.float32([-1,1])/length[:,None]
    pool=[]
    for radius in (10,17,26,38):
        for offset in (-.6,-.3,.3,.6):
            shifted=lines+np.tile(normal*radius*offset,(1,2))
            coords=samples(shifted,np.full(len(lines),radius))
            centre=coords[:,:,1,1]
            x,y=centre[:,:,0].round().astype(int),centre[:,:,1].round().astype(int)
            inside=((x>=120)&(x<w-120)&(y>=120)&(y<h-120)).all(1)
            x,y=x.clip(0,w-1),y.clip(0,h-1)
            inside&=valid[y,x].all(1)
            occ=obstruction[(y/2.75).astype(int),(x/2.75).astype(int)]
            visible_fraction=(occ>.42).mean(1)
            response=extract(agreement,coords).max(axis=(2,3)).mean(axis=1)
            depth,extent=contrast(extract(linear,coords))
            score=depth.clip(0,.3)*extent*response*np.sqrt(length)*(1-.85*visible_fraction)
            for j in np.where(inside&(depth>.035)&(extent>=.58)&(response>.25))[0]:
                pool.append((float(score[j]),j,radius,shifted[j],float(visible_fraction[j]),float(response[j])))
    # Nearby edges with the same direction often describe one physical line.
    selected=[]
    for score,j,r,line,occ,edge in sorted(pool,key=lambda t:-t[0]):
        mid=(line[:2]+line[2:])/2
        if any(np.linalg.norm(mid-p['mid'])<65 for p in selected):
            continue
        selected.append(dict(mid=mid,line=line,r=r,visible=occ,edge=edge,score=score))
        if len(selected)>=240:
            break
    print('segments',len(lines),'proposals',len(selected),flush=True)
    return selected


def assess(coords,img,H,mask):
    points=project(coords,H)
    # Use a dilated saturation sentinel and smooth Bayer-scale residuals.
    vals=extract(img,points)
    h,w=img.shape
    x,y=points[...,0],points[...,1]
    inside=((x>=3)&(x<w-3)&(y>=3)&(y<h-3)).all(axis=(1,2,3))
    clipped=extract(mask,points).max(axis=(1,2,3))>0
    ok=inside&~clipped
    depth,extent=contrast(vals)
    return ok,depth,extent,inside


def inspect(root,geo,out,selected=None,simulation=None,perturb=None):
    if selected is None:
        selected=propose(root,out)
    if not selected:
        raise ValueError('No repeatable candidates proposed')
    lines=np.float32([x['line'] for x in selected])
    radii=np.float32([x['r'] for x in selected])
    coords=np.concatenate([samples(lines,radii,k) for k in [0,-3,3]])
    with (root/'quality.csv').open() as f:
        rows=list(csv.DictReader(f))
    with (geo/'geometry.csv').open() as f:
        meta={r['id']:r for r in csv.DictReader(f)}
    for item in selected:
        item['frames']=[]
    best={}
    for row in rows:
        q=np.load(root/'focus'/(row['id']+'.npy'))
        best[row['group']]=np.maximum(best.get(row['group'],0),q)
    for row in rows:
        name,group=row['id'],row['group']
        close=float(meta[name]['mm'])>=80
        M=np.vstack([np.loadtxt(root/(group+'-align.txt')),[0,0,1]]) if close else np.eye(3)
        half=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
        H=np.linalg.inv(np.diag([2.75,2.75,1])@np.load(geo/(name+'.npy'))@half)@M
        raw=np.load(root/'raw'/(name+'.npy'),mmap_mode='r')
        mask=cv.dilate(np.uint8(raw==65535)*255,np.ones((7,7),'uint8'))
        if simulation is not None:
            # Project synthetic attenuation only onto a separate floating copy.
            attenuation=cv.warpPerspective(simulation,H,raw.shape[::-1])
            raw=raw*(1-attenuation)
        img=cv.GaussianBlur(raw,(5,5),1.15)
        probe=coords if perturb is None else perturb(coords,row,close)
        ok,depth,extent,inside=[a.reshape(3,-1) for a in assess(probe,img,H,mask)]
        q=np.load(root/'focus'/(name+'.npy'))
        for i,item in enumerate(selected):
            xy=M@np.r_[item['mid'],1.]
            x,y=np.clip(np.int32(xy[:2]*[48/5929,36/4658]),0,[47,35])
            focus=float(q[y,x]/best[group][y,x]) if best[group][y,x]>0 else None
            light=float(meta[name]['left_right'])
            kind='85' if close else 'L' if light>.5 else 'R' if light<-.5 else 'F'
            state=('outside' if not inside[0,i] else 'clipped' if not ok[0,i] else
                   'unknown' if focus is None else 'soft' if focus<.8 else 'valid')
            hit=bool(depth[0,i]>.025 and extent[0,i]>=.58)
            controls=[float(depth[k,i]) for k in (1,2) if ok[k,i]]
            item['frames'].append([name,group,kind,state,focus,float(depth[0,i]) if ok[0,i] else None,
                                  hit and state=='valid',controls])
    if out is None:
        return
    np.save(out/'lines.npy',lines)
    (out/'profiles.json').write_text(json.dumps(selected,default=lambda x:x.tolist(),allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','geo','out'):
        p.add_argument(key,type=Path)
    inspect(**vars(p.parse_args()))
