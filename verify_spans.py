"""Exploratory extension of close IR candidates, verified independently of image enhancement."""
import json
import argparse
from pathlib import Path
import csv

import numpy as np
import profiles
from ir_audit import geometry,bridge
from rank_strokes import evaluate,visible_check


def spanning(a,b):
    x,u,_=geometry(a)
    y,v,_=geometry(b)
    start=x-24*u*(1 if u@(y-x)>0 else -1)
    end=y+24*v*(1 if v@(y-x)>0 else -1)
    return np.r_[start,end]


def run(root,geo,out):
    items=json.loads((out/'audit.js').read_text().split('=',1)[1])['items']
    lines={q['id']:np.array(q['line']) for q in items}
    probes=[]
    image=np.load(root/'mosaic.npy',mmap_mode='r')
    for i,(k,a) in enumerate(lines.items()):
        for l,b in list(lines.items())[:i]:
            if any(q['group']!='ir' for q in items if q['id'] in (k,l)):
                continue
            if np.linalg.norm(geometry(a)[0]-geometry(b)[0])>85:
                continue
            line=spanning(a,b)
            for r in (11,18):
                length,depth,support=bridge(image,a,b,r)
                probes.append(dict(pair=k+'+'+l,mid=((line[:2]+line[2:])/2).tolist(),
                                   line=line.tolist(),r=r,length=length,depth=depth,support=support,
                                   visible=0,score=0))
    dest=out/'spans'
    dest.mkdir(exist_ok=True)
    with (out/'spans.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('pair radius length depth fraction rgb hit85 n85 hitF nF hitL nL hitR nR margin'.split())
        if not probes:
            return
        profiles.inspect(root,geo,dest,probes)
        for item,rgb in zip(probes,visible_check(probes,profiles.read(out/'visible.png',1))):
            counts=[]
            for key in ('85','F','L','R'):
                group=[r for r in item['frames'] if r[2]==key and r[3]=='valid']
                counts.extend([sum(r[6] for r in group),len(group)])
            row=evaluate(dict(item,rgb=float(rgb)))
            w.writerow([item['pair'],item['r'],item['length'],item['depth'],item['support'],rgb,*counts,row['margin']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','out'):
        p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
