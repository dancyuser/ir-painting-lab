"""Conservative Wiener sensitivity test. Processing is never used as independent evidence."""
import argparse
import csv
from pathlib import Path
import numpy as np
import cv2 as cv
from scipy import fft
from curves import curved,coverage,ridges


def wiener(a,sigma,k=.12):
    # DC normalized Tikhonov inverse, bounded gain. Reflect boundaries.
    p=48
    block=np.pad(a,p,mode='reflect')
    h,w=block.shape
    fy=np.exp(-2*(np.pi*sigma*fft.fftfreq(h))**2).astype('f')
    fx=np.exp(-2*(np.pi*sigma*fft.rfftfreq(w))**2).astype('f')
    transfer=fy[:,None]*fx[None,:]
    gain=transfer*(1+k)/(transfer**2+k)
    # Keep the original high frequencies outside the recoverable band.
    np.maximum(gain,1,out=gain)
    return fft.irfft2(fft.rfft2(block,workers=4)*gain,s=block.shape,workers=4)[p:-p,p:-p]


def run(root,v6,out):
    out.mkdir(exist_ok=True,parents=True)
    image=np.load(root/'mosaic.npy',mmap_mode='r')
    mask,paths=curved(image.shape)
    with (v6/'blur-curves.csv').open() as f:
        sigma=float(next(csv.DictReader(f))['sigma'])
    blurred=cv.GaussianBlur(mask,(0,0),sigma)
    for s in (2.,sigma):
        trial=[]
        for injected in (False,True):
            linear=np.float32(image*(1-blurred) if injected else image)
            result=wiener(linear,s)
            if not injected:
                np.save(out/f'inverse{round(s)}.npy',result)
            thin=ridges(np.log(np.maximum(result,1)))
            trial.append(coverage(thin,paths))
            print(s,injected,'skeleton',int(thin.sum()),'matches',int((trial[-1]>=.7).sum()),flush=True)
        before,after=trial
        with (out/f'inverse{round(s)}.csv').open('w',newline='') as f:
            writer=csv.writer(f)
            writer.writerow('x y width pct gap baseline detected new'.split())
            for (r,gap,_),a,b in zip(paths,before,after):
                writer.writerow([int(r['x']),int(r['y']),r['width'],r['pct'],gap,a,b,
                                 int(b>=.7 and a<.7 and b-a>=.3)])
        print(s,'new',sum((after>=.7)&(before<.7)&(after-before>=.3)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','v6','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
