"""Challenge the short list against registration, exposure and surface ambiguity."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from ir_audit import geometry,sample,read
from spectral import edge,dilate


def crossing(a,r,gray,ir):
    # Require a distinct transverse visible step AND a continuing IR valley.
    p,u,n=geometry(a)
    t=np.arange(-72,73)
    centers=p+t[:,None]*u
    visible=sample(gray,centers[:,None,:]/2.75+n*np.arange(-2,3)[None,:,None]).astype('f').mean(1)
    change=abs(visible[22:]-visible[:-22])
    loc=np.argmax(change)+11
    pos=np.clip(loc,18,len(t)-19)
    coords=centers[:,None,:]+n*np.array([-r,0,r])[None,:,None]
    v=sample(ir,coords)
    depth=1-v[:,1]/np.maximum(1,np.minimum(v[:,0],v[:,2]))
    left=(depth[pos-18:pos]>.025).mean()
    right=(depth[pos:pos+18]>.025).mean()
    return int(change.max()>=32 and abs(t[loc])<=24 and min(left,right)>=.7)


def run(root,out):
    data=json.loads((out/'audit.js').read_text().split('=',1)[1])['items']
    linear=cv.GaussianBlur(np.load(root/'mosaic.npy'),(0,0),1.6)
    ir=read(out/'ir.png')
    ie=edge(ir,1.3)
    ie/=max(1,np.percentile(ie[read(out/'unknown.png')==0],90))
    risk=read(out/'risk.png')
    gray=read(out/'visible.png')
    for t in data:
        t['passed']=0
        t['trials']=0
        t['cross']=crossing(np.array(t['line']),t['r'],gray,linear)
    for vis in [read(root/'visible.png',1),read(out/'visible.png',1)]:
        tone=cv.blur(cv.cvtColor(vis,cv.COLOR_BGR2GRAY),(25,25))
        for sigma in [1.5,2.25,3.]:
            rgb=np.maximum.reduce([edge(c,sigma) for c in cv.split(vis)])
            rgb/=max(1,np.percentile(rgb[tone>=45],90))
            for err in [4,7,10]:
                unique=np.float32((ie>=1)&(dilate(rgb,err)<.5))
                for t in data:
                    p,u,n=geometry(np.array(t['line']))
                    pts=(p+np.linspace(-23,23,36)[:,None,None]*u+np.arange(-15,16)[None,:,None]*n)/2.75
                    strength=(sample(unique,pts).max(1)>.32).mean()
                    surface=(sample(risk,pts).max(1)>80).mean()
                    y=sample(tone,pts).min(1)
                    for floor in (35,45,55):
                        t['trials']+=1
                        t['passed']+=int(strength>=.33 and surface<=.25 and (y<floor).mean()<=.25)
    with (out/'stress.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['id','group','passes','trials','cross'])
        for t in data:
            writer.writerow([t['id'],t['group'],t['passed'],t['trials'],t['cross']])
            if t['group']=='ir' or t['passed']>=27 or t['cross']:
                print(t['id'],t['group'],t['passed'],t['trials'],t['cross'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    run(**vars(p.parse_args()))
