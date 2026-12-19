"""Digital injection on a private copy of the linear mosaic. No file changes to inputs."""
import argparse
import csv
import shutil
from pathlib import Path

import numpy as np



def signals(shape, seed=1985):
    h,w=shape
    rng=np.random.default_rng(seed)
    # Disjoint 176 px cells leave room for matching and flank measurements.
    positions=[(x,y) for y in range(180,h-170,176) for x in range(180,w-170,176)]
    rng.shuffle(positions)
    conditions=[(d,c) for d in (1,2,4,8,12) for c in (1,2,3,5,8,12,20)]
    repeats=len(positions)//len(conditions)
    if not repeats:
        raise ValueError('Insufficient area')
    for (x,y),(width,pct) in zip(positions,conditions*repeats):
        yield dict(x=x+rng.uniform(-14,14),y=y+rng.uniform(-14,14),
                   angle=rng.uniform(0,np.pi),width=width,pct=pct)


def attenuation(shape, rows):
    result=np.zeros(shape,'f')
    for r in rows:
        x,y=int(r['x']),int(r['y'])
        yy,xx=np.mgrid[y-72:y+72,x-72:x+72]
        xx,yy=xx-r['x'],yy-r['y']
        a,b=np.cos(r['angle']),np.sin(r['angle'])
        cross=yy*a-xx*b
        along=xx*a+yy*b
        result[y-72:y+72,x-72:x+72]=r['pct']/100*np.exp(-4*np.log(2)*(cross/r['width'])**2)*np.clip((56-abs(along))/8,0,1)
    return result


def prepare(root,out):
    out.mkdir(parents=True,exist_ok=False)
    a=np.load(root/'mosaic.npy',mmap_mode='r')
    rows=list(signals(a.shape))
    with (out/'truth.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mask=attenuation(a.shape,rows)
    np.save(out/'mask.npy',mask)
    np.save(out/'mosaic.npy',a*(1-mask))
    for name in ['visible.png','coverage.png','global-only.png']:
        shutil.copyfile(root/name,out/name)
    print(len(rows),'test lines',flush=True)


def baseline(root,geo,out,model,device):
    import dense_edges
    import profiles
    import rank_strokes
    legacy=out/'legacy'
    dense_edges.run(out,legacy,model,device)
    profiles.inspect(root,geo,legacy,profiles.propose(out,legacy),np.load(out/'mask.npy'))
    rank_strokes.run(root,legacy,preview=legacy/'ir.png')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['root','out']:
        p.add_argument(k,type=Path)
    p.add_argument('--geo',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--device',type=int)
    args=p.parse_args()
    if any(v is not None for v in (args.model,args.geo,args.device)):
        if None in (args.model,args.geo,args.device):
            p.error('Specify --geo, --model and --device together')
        baseline(**vars(args))
    else:
        prepare(args.root,args.out)
