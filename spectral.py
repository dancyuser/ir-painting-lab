"""Locally validated VIS/IR registration and qualitative, non-radiometric comparisons."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy.spatial import cKDTree
from visible_auto import describe
from compare import read,save


def match_points(gray,ir):
    p,a=describe(gray)
    q,b=describe(ir)
    bf=cv.BFMatcher()
    reverse=bf.match(b,a)
    pairs=[(m.queryIdx,m.trainIdx) for m,n in bf.knnMatch(a,b,k=2)
           if m.distance<.82*n.distance and reverse[m.trainIdx].trainIdx==m.queryIdx]
    if not pairs:
        return np.empty((0,2)),np.empty((0,2))
    i,j=np.array(pairs).T
    delta=p[i]-q[j]
    good=np.linalg.norm(delta,axis=1)<10
    return q[j][good],delta[good]


def predict(xy,p,d):
    dist,j=cKDTree(p).query(xy,k=min(12,len(p)))
    w=np.exp(-.5*(dist/158)**2)
    return (d[j]*w[...,None]).sum(1)/np.maximum(2.5,w.sum(1))[:,None]


def gradient_field(gray,ir):
    # Fit displacements from gradient images only. Check on separate SIFT matches.
    h,w=gray.shape
    coarse=np.zeros((13,17,2),'f')
    weight=np.zeros((13,17),'f')
    a,b=[np.minimum(edge(x,2.),75).astype('f') for x in (gray,ir)]
    for j,y in enumerate(np.linspace(0,h-1,13,dtype=int)):
        for i,x in enumerate(np.linspace(0,w-1,17,dtype=int)):
            sl=np.s_[max(0,y-116):y+116,max(0,x-116):x+116]
            try:
                corr,M=cv.findTransformECC(b[sl],a[sl],np.eye(2,3,dtype='f'),
                    cv.MOTION_TRANSLATION,(cv.TERM_CRITERIA_COUNT|cv.TERM_CRITERIA_EPS,18,.01))
            except cv.error:
                continue
            if corr>.45 and np.linalg.norm(M[:,2])<8:
                weight[j,i]=corr
                coarse[j,i]=M[:,2]*corr
    coarse=cv.GaussianBlur(coarse,(5,5),.95)
    coarse/=np.maximum(cv.GaussianBlur(weight,(5,5),.95),.35)[:,:,None]
    return cv.resize(coarse,(w,h),interpolation=cv.INTER_LINEAR)


def align(color,ir):
    h,w=ir.shape
    p,d=match_points(cv.cvtColor(color,cv.COLOR_BGR2GRAY),ir)
    field=np.zeros((h,w,2),'f')
    stats=dict(matches=len(p),accepted=False)
    if len(p)>=30:
        folds=(p[:,0]//240+3*(p[:,1]//240))%5
        held=np.zeros_like(d)
        for k in range(5):
            test=folds==k
            if (~test).sum()>=10 and test.any():
                held[test]=predict(p[test],p[~test],d[~test])
        before,after=[np.percentile(np.linalg.norm(err,axis=1),[50,90]) for err in [d,d-held]]
        stats.update(before=before.tolist(),after=after.tolist())
        if after[0]<before[0]*.95 and after[1]<=before[1]:
            gy,gx=np.mgrid[0:h-1:65j,0:w-1:81j]
            coarse=predict(np.stack((gx,gy),axis=-1).reshape(-1,2),p,d).reshape(65,81,2)
            field=cv.resize(np.float32(coarse),(w,h),interpolation=cv.INTER_LINEAR)
            stats['accepted']='local'
        trial=gradient_field(cv.cvtColor(color,cv.COLOR_BGR2GRAY),ir)
        delta=trial[p[:,1].astype(int),p[:,0].astype(int)]
        ecc=np.percentile(np.linalg.norm(d-delta,axis=1),[50,90])
        stats.update(ecc=ecc.tolist())
        if ecc[0]<min(before[0]*.95,after[0]) and ecc[1]<=before[1]:
            field=trial
            stats['accepted']='ecc'
    y,x=np.indices((h,w),dtype='f')
    return cv.remap(color,x+field[:,:,0],y+field[:,:,1],cv.INTER_LINEAR),stats,field


def edge(a,sigma):
    a=cv.GaussianBlur(a.astype('f'),(0,0),sigma)
    return cv.magnitude(cv.Sobel(a,cv.CV_32F,1,0),cv.Sobel(a,cv.CV_32F,0,1))


def dilate(a,r):
    return cv.dilate(a,np.ones((2*r+1,2*r+1),'uint8'))


def comparison(vis,ir,error):
    gray=cv.cvtColor(vis,cv.COLOR_BGR2GRAY)
    invalid=(cv.blur(gray,(25,25))<45)|(gray>=249)|(ir>=253)|(ir<8)
    invalid=dilate(invalid.astype('uint8'),3)>0
    # Broad gradients normalize different tonal curves, NOT physical reflectance.
    ref=edge(ir,1.3)
    common=(~invalid)&(ref>np.percentile(ref,80))
    options=[]
    for s in (1.,1.5,2.,2.5,3.):
        a=edge(gray,s)
        corr=np.corrcoef(ref[common],a[common])[0,1] if common.sum()>20 else 0
        options.append((float(corr) if np.isfinite(corr) else 0,s))
    corr,s=max(options)
    rgb=np.maximum.reduce([edge(c,s) for c in cv.split(vis)])
    def norm(x):
        return x/max(1,np.percentile(x[~invalid],90)) if (~invalid).any() else x*0
    a,b=norm(ref),norm(rgb)
    near_a,near_b=dilate(a,error),dilate(b,error)
    ir_only=(a>=1)&(near_b<.5)
    vis_only=(b>=1)&(near_a<.5)
    shared=((a>=1)&(near_b>=1))|((b>=1)&(near_a>=1))
    masks=[np.uint8(m&~invalid)*255 for m in (ir_only,vis_only,shared)]
    return masks,np.uint8(invalid)*255,dict(sigma=s,correlation=corr)


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    phone=read(root/'visible.png',1)
    h,w=phone.shape[:2]
    ir=cv.resize(read(root/'mosaic.png'),(w,h),interpolation=cv.INTER_AREA)
    vis,stats,field=align(phone,ir)
    error=max(4,int(np.ceil(stats.get({'ecc':'ecc','local':'after'}.get(stats['accepted'],'before'),[0,5])[1])))
    masks,unknown,fit=comparison(vis,ir,error)
    np.save(out/'field.npy',field)
    save(out/'visible.png',vis)
    save(out/'ir.png',ir)
    # False color R <- NIR, G <- red, B <- green. Preview only.
    save(out/'irfc.png',cv.merge([vis[:,:,1],vis[:,:,2],ir]))
    save(out/'unknown.png',unknown)
    overlay=cv.cvtColor(np.uint8(ir*.63),cv.COLOR_GRAY2BGR)
    overlay[unknown>0]=(48,39,35)
    for name,mask,c in zip(['ir-only','vis-only','common'],masks,[(60,165,255),(220,225,12),(194,177,186)]):
        save(out/(name+'.png'),mask)
        overlay[mask>0]=c
        stats[name]=int(np.count_nonzero(mask))
    save(out/'comparison.png',overlay)
    # Local bright discontinuities may reflect damage, impasto or glare.
    gray=cv.cvtColor(vis,cv.COLOR_BGR2GRAY)
    hat=cv.morphologyEx(gray,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(25,25)))
    risk=dilate(np.uint8(hat>36),error)*255
    save(out/'surface.png',risk)
    # Unsupervised partition of relative channel values. Exclude low-information pixels.
    feature=np.stack([vis[:,:,2],vis[:,:,1],vis[:,:,0],ir],axis=-1).astype('f')
    feature=cv.GaussianBlur(feature,(0,0),2)
    feature/=np.maximum(1,feature.sum(2,keepdims=True))
    cv.setRNGSeed(7)
    train=feature[::6,::6][unknown[::6,::6]==0]
    _,_,centers=cv.kmeans(train,7,None,(cv.TERM_CRITERIA_EPS|cv.TERM_CRITERIA_MAX_ITER,40,.00001),4,cv.KMEANS_PP_CENTERS)
    centers=centers[centers[:,3].argsort()]
    index=cKDTree(centers).query(feature)[1]
    colors=np.array([[78,48,104],[113,92,167],[88,152,213],[119,195,189],[235,202,103],[228,133,65],[168,63,48]],'uint8')
    partition=colors[index][:,:,::-1].copy()
    partition[unknown>0]=32
    save(out/'clusters.png',partition)
    stats.update(fit,tolerance=error,unknown=float((unknown>0).mean()),centroids=centers.tolist())
    (out/'spectral.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
