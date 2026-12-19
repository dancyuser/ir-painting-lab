"""Exploratory ridge map, local Fourier rejection and digital curved-line controls."""
import argparse
import csv
from pathlib import Path

import cv2 as cv
import numpy as np
from skimage.filters import sato
from skimage.morphology import skeletonize
from probe import signals


def despike(image, size=256):
    # Overlap-add a narrow notch correction only for exceptional spectral peaks.
    h,w=image.shape
    stride=size//2
    src=np.pad(image,((stride,size),(stride,size)),mode='reflect')
    window=np.outer(np.hanning(size),np.hanning(size)).astype('f')
    delta=np.zeros_like(src)
    weight=np.zeros_like(src)
    f=np.fft.fftfreq(size)*size
    rad=np.hypot(f[:,None],f)
    band=(rad>=10)&(rad<=size/4)
    peaks=[]
    for y in range(0,h+stride,stride):
        for x in range(0,w+stride,stride):
            roi=np.s_[y:y+size,x:x+size]
            block=src[roi]
            weight[roi]+=window**2
            high=block-cv.GaussianBlur(block,(0,0),5)
            spec=np.fft.fft2(high*window)
            amp=np.abs(spec).astype('f')
            mean=cv.blur(amp,(13,13),borderType=cv.BORDER_REFLECT)
            ratio=amp/(mean+1e-5)
            mask=(ratio>8)&band&(amp==cv.dilate(amp,np.ones((5,5),'uint8')))
            if not mask.any():
                continue
            # Enforce conjugate symmetry even at the unshifted spectrum boundary.
            mask|=np.roll(mask[::-1,::-1],(1,1),(0,1))
            padded=np.pad(mask.astype('f'),5,mode='wrap')
            notch=cv.GaussianBlur(padded,(9,9),1.1)[5:-5,5:-5]
            notch=np.minimum(.82,notch*6.2)
            delta[roi]+=np.fft.ifft2(spec*notch).real*window
            iy,ix=np.unravel_index(np.argmax(ratio*mask),mask.shape)
            peaks.append([x,y,float(size/rad[iy,ix]),float(ratio[iy,ix])])
    inner=np.s_[stride:stride+h,stride:stride+w]
    return image-delta[inner]/np.maximum(weight[inner],1e-6),peaks


def centers(tile):
    # Keep only local maxima across a ridge. Skeletonizing a filled texture
    # region directly can create a mesh of unrelated medial axes.
    best=np.zeros_like(tile)
    for sigma in (1.3,2.5,4.5):
        score=sato(tile,sigmas=(sigma,),black_ridges=True)
        y,x=np.where(score>.009)
        if not len(x):
            continue
        a=cv.GaussianBlur(tile,(0,0),sigma)
        xx=cv.Sobel(a,cv.CV_32F,2,0)[y,x]
        yy=cv.Sobel(a,cv.CV_32F,0,2)[y,x]
        xy=cv.Sobel(a,cv.CV_32F,1,1)[y,x]
        theta=.5*np.arctan2(2*xy,xx-yy)
        u,v=np.cos(theta),np.sin(theta)
        def cross(arr,r):
            # Chunk rows to stay within remap's coordinate limits.
            n=len(x)
            grid=np.empty(((n+511)//512,512,2),'f')
            grid.fill(0)
            coords=grid.reshape(-1,2)[:n]
            coords[:,0]=x+r*u
            coords[:,1]=y+r*v
            return cv.remap(arr,grid,None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT).ravel()[:n]
        peak=score[y,x]
        local=(peak>=cross(score,1.35))&(peak>cross(score,-1.35))
        flank=np.minimum(cross(a,2.7*sigma),cross(a,-2.7*sigma))-a[y,x]
        retain=local&(flank>.006)
        best[y[retain],x[retain]]=1
    return best


def ridges(gray):
    response=np.zeros_like(gray)
    for y in range(0,len(gray),512):
        start=max(0,y-40)
        tile=gray[start:y+552]
        response[y:y+512]=centers(tile)[y-start:y-start+512]
    mask=cv.morphologyEx(response.astype('uint8'),cv.MORPH_CLOSE,
                         cv.getStructuringElement(cv.MORPH_ELLIPSE,(3,3)))
    thin=skeletonize(mask!=0).astype('uint8')
    _,labels,stats,_=cv.connectedComponentsWithStats(thin)
    keep=stats[:,cv.CC_STAT_AREA]>=42
    keep[0]=False
    return keep[labels].astype('uint8')


def curved(shape):
    mask=np.zeros(shape,'f')
    paths=[]
    for i,row in enumerate(signals(shape,seed=419)):
        x,y=int(row['x']),int(row['y'])
        a,b=np.cos(row['angle']),np.sin(row['angle'])
        yy,xx=np.mgrid[y-72:y+72,x-72:x+72]
        u=(xx-x)*a+(yy-y)*b
        v=-(xx-x)*b+(yy-y)*a
        bend=(-1 if i%2 else 1)*17
        gap=(i//2)%2
        envelope=np.clip((54-abs(u))/4,0,1)
        if gap:
            envelope*=np.clip((abs(u)-4)/2,0,1)
        d=v-bend*(u/50)**2
        mask[y-72:y+72,x-72:x+72]=row['pct']*.01*envelope*np.exp(-4*np.log(2)*(d/row['width'])**2)
        t=np.linspace(-49,49,99)
        path=np.rint([x+t*a-bend*(t/50)**2*b,y+t*b+bend*(t/50)**2*a]).astype(int)
        paths.append((row,gap,path))
    return mask,paths


def coverage(thin,paths):
    near=cv.distanceTransform(1-thin,cv.DIST_L2,5)<=3
    return np.array([near[y,x].mean() for _,_,(x,y) in paths])


def blur_test(image,out,mask,paths):
    # Approximate the sharper end of scene transitions, not a measured PSF.
    with (out/'edge-widths.csv').open() as f:
        widths=[float(x['mosaic_px']) for x in csv.DictReader(f) if float(x['mm'])==85]
    if not widths:
        raise ValueError('No natural edge measurements at 85 mm')
    sigma=float(np.percentile(widths,10))/2.5631
    trial=image+np.log1p(-cv.GaussianBlur(mask,(0,0),sigma))
    before=coverage(cv.imread(str(out/'original.png'),0)//255,paths)
    after=coverage(ridges(trial),paths)
    with (out/'blur-curves.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('x y width pct gap baseline detected new sigma'.split())
        for (r,gap,_),a,b in zip(paths,before,after):
            writer.writerow([int(r['x']),int(r['y']),r['width'],r['pct'],gap,a,b,
                             int(b>=.7 and a<.7 and b-a>=.3),sigma])
    print('blur sigma',sigma,'found',sum((after>=.7)&(before<.7)&(after-before>=.3)))


def run(root,out):
    out.mkdir(exist_ok=True,parents=True)
    image=np.log(np.maximum(1,np.load(root/'mosaic.npy')))
    cleaned,peaks=despike(image)
    print('notched windows',len(peaks),flush=True)
    with (out/'periods.csv').open('w',newline='') as f:
        csv.writer(f).writerows([['x','y','period_px','peak_ratio'],*peaks])
    np.save(out/'correction.npy',image-cleaned)
    mask,paths=curved(image.shape)
    for name,src in [('original',image),('filtered',cleaned)]:
        thin=ridges(src)
        cv.imwrite(str(out/(name+'.png')),thin*255)
        baseline=coverage(thin,paths)
        print(name,'baseline',int((baseline>=.7).sum()),flush=True)
        trial=image+np.log1p(-mask)
        if name=='filtered':
            trial,_=despike(trial)
        detected=coverage(ridges(trial),paths)
        with (out/(name+'-curves.csv')).open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow('x y width pct gap baseline detected new'.split())
            for (r,gap,_),before,after in zip(paths,baseline,detected):
                writer.writerow([int(r['x']),int(r['y']),r['width'],r['pct'],gap,before,after,
                                 int(after>=.7 and before<.7 and after-before>=.3)])
        print(name,'recovered',sum((detected>=.7)&(baseline<.7)&(detected-baseline>=.3)),flush=True)


    blur_test(image,out,mask,paths)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
