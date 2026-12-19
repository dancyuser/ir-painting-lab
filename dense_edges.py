"""DexiNed on full-scale IR and visible images with smooth overlap blending."""
import argparse
import hashlib
from pathlib import Path

import cv2 as cv
import numpy as np
from neural import read, save, session, evidence


def blend(image, predict, size=(480,640)):
    h,w=image.shape[:2]
    th,tw=size
    dy,dx=th//2,tw//2
    src=cv.copyMakeBorder(image,dy,th,dx,tw,cv.BORDER_REFLECT_101)
    acc=np.zeros(src.shape[:2],np.float32)
    norm=np.zeros_like(acc)
    window=np.outer(cv.getGaussianKernel(th,th*.16),cv.getGaussianKernel(tw,tw*.16)).astype('f')
    for y in range(0,h+dy,dy):
        for x in range(0,w+dx,dx):
            tile=src[y:y+th,x:x+tw]
            acc[y:y+th,x:x+tw]+=predict(tile)*window
            norm[y:y+th,x:x+tw]+=window
    region=np.s_[dy:dy+h,dx:dx+w]
    return acc[region]/norm[region]


def run(root,out,model,device):
    if hashlib.sha1(model.read_bytes()).hexdigest()!='f86f2d32c3cf892771f76b5e6b629b16a66510e9':
        raise ValueError('Use OpenCV Zoo DexiNed 2024sep')
    out.mkdir(parents=True,exist_ok=True)
    net=session(model,device,out)

    def predict(tile):
        blob=cv.dnn.blobFromImage(tile,mean=(103.5,116.2,123.6))
        logits=net.run(None,{'img':blob})
        return np.mean([1/(1+np.exp(-t.squeeze().clip(-50,50))) for t in logits],axis=0)

    # Avoid per-tile contrast stretching, which can exaggerate weak edges.
    a=np.load(root/'mosaic.npy',mmap_mode='r')
    low,high=np.percentile(a[::4,::4],[.4,99.7])
    gray=np.uint8(np.clip((a-low)*255/max(high-low,1e-6),0,255))
    ir=cv.createCLAHE(2,(48,38)).apply(gray)
    save(out/'ir.png',ir)
    for name,img in [('rgb',read(root/'visible.png',1)),('ir-half',cv.pyrDown(ir)),('ir-full',ir)]:
        if img.ndim==2:
            img=cv.cvtColor(img,cv.COLOR_GRAY2BGR)
        result=blend(img,predict)
        save(out/(name+'-edges.png'),np.rint(result*65535).astype('uint16'))
        print(name,result.shape,np.percentile(result,[50,90,95,99,99.9,100]),flush=True)
    evidence(net,out,'full-dml')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','out','model'):
        p.add_argument(k,type=Path)
    p.add_argument('--device',required=True,type=int)
    run(**vars(p.parse_args()))
