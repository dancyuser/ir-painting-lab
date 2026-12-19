"""Make small local previews from pre-fusion raw arrays, independent of JPEG tone curves."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from profiles import project,save


def build(root,geo,out,items=None):
    if items is None:
        items=json.loads((out/'profiles.json').read_text())
    dest=out/'frames'
    dest.mkdir(exist_ok=True)
    # Produce one square contact sheet per exposure, indexed by proposal ID.
    n=int(np.ceil(np.sqrt(len(items))))
    s=176
    centers=np.zeros((n*n,2),'f')
    centers[:len(items)]=[t['mid'] for t in items]
    axis=(np.arange(s,dtype='f')+.5-s/2)*2
    offsets=np.stack(np.meshgrid(axis,axis),axis=-1)
    grid=centers[:,None,None,:]+offsets
    grid=grid.reshape(n,n,s,s,2).transpose(0,2,1,3,4).reshape(n*s,n*s,2)
    with (root/'quality.csv').open() as f:
        for row in csv.DictReader(f):
            name,group=row['id'],row['group']
            M=np.eye(3)
            if (root/(group+'-align.txt')).exists():
                M[:2]=np.loadtxt(root/(group+'-align.txt'))
            half=np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
            H=np.linalg.inv(np.diag([2.75,2.75,1])@np.load(geo/(name+'.npy'))@half)@M
            raw=np.load(root/'raw'/(name+'.npy'),mmap_mode='r')
            im=cv.remap(raw,project(grid,H),None,cv.INTER_LINEAR)
            # A common stretch per frame preserves spatial illumination changes.
            ceiling=np.percentile(raw[::10,::10],99.8)
            img=np.uint8(255*np.sqrt(np.clip(im.astype('f')/max(1,ceiling),0,1)))
            save(dest/(name+'.jpg'),img)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','out'):
        p.add_argument(k,type=Path)
    build(**vars(p.parse_args()))
