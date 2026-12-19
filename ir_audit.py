"""Screen multispectral differences. No feature is automatically called an underdrawing."""
from pathlib import Path
import argparse
import json
import csv

import cv2 as cv
import numpy as np
from profiles import read,save
from recovery import read as table
from hdr_series import preview


def geometry(a):
    u=a[2:]-a[:2]
    u/=np.linalg.norm(u)
    return (a[2:]+a[:2])/2,u,np.array([-u[1],u[0]])


def neighbors(a,b,angle=15,off=8,reach=72):
    p,u,n=geometry(a)
    q,v,m=geometry(b)
    d=q-p
    return (np.linalg.norm(d)<=reach and abs(u@v)>=np.cos(np.deg2rad(angle))
            and max(abs(n@d),abs(m@d))<=off)


def sample(img,pts):
    return cv.remap(img,pts.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REFLECT)


def bridge(image,a,b,r):
    p,u,n=geometry(a)
    q,v,m=geometry(b)
    if u@(q-p)<0:
        u=-u
    if u@v<0:
        v=-v
    start=p-24*u
    stop=q+24*v
    axis=stop-start
    length=np.linalg.norm(axis)
    normal=np.array([-axis[1],axis[0]])/length
    pts=np.linspace(start,stop,round(length)+1)
    offsets=(np.arange(-1,2)[:,None]+np.array([-.18,0,.18]))*r
    val=sample(image,pts[:,None,:]+normal*offsets.flatten()[None,:,None]).reshape(len(pts),3,3).mean(2)
    low=np.minimum(val[:,0],val[:,2])
    depth=1-val[:,1]/np.maximum(1,low)
    return round(float(length),2),round(float(np.median(depth)),4),round(float(np.mean(depth>.025)),3)


def describe(a,planes):
    p,u,n=geometry(a)
    coords=p+np.linspace(-23,23,36)[:,None,None]*u+np.arange(-15,16)[None,:,None]*n
    # Estimate the extent of IR-exclusive boundaries close to either flank.
    v={k:sample(im,coords/2.75) for k,im in planes.items()}
    fraction=lambda k:round(float((v[k].max(1)>80).mean()),3)
    return dict(unknown=fraction('unknown'),surface=fraction('risk'),ir=fraction('ir-only'),
                visible=fraction('vis-only'),shared=fraction('common'),
                tone=round(float(np.median(v['gray'])),1))


def read_items(v5,v6,out):
    for name,path in [('S',v5/'accepted.js'),('W',v6/'data.js')]:
        for t in json.loads(path.read_text().split('=',1)[1]):
            yield name+str(t['id']),t['line'],t['r'],not t['flags']
    for r in table(out/'real'/'regions.csv'):
        if not r['flags'] or int(r['weak']):
            yield 'M'+r['id'],[float(r[k]) for k in ('x1','y1','x2','y2')],int(r['radius']),not r['flags']


def run(root,v5,v6,out):
    planes={k:read(out/(k+'.png')) for k in ('unknown','surface','ir-only','vis-only','common','cracks')}
    planes['gray']=read(out/'visible.png')
    planes['risk']=np.maximum(planes['surface'],cv.dilate(np.uint8(planes['cracks']>=128)*255,np.ones((11,11),'uint8')))
    save(out/'risk.png',planes['risk'])
    im=np.load(root/'mosaic.npy',mmap_mode='r')
    data=[]
    for name,line,r,strict in read_items(v5,v6,out):
        a=np.array(line,float)
        item=dict(id=name,line=line,r=r,strict=strict,**describe(a,planes))
        item['group']=('dark' if item['unknown']>.25 else 'surface' if item['surface']>.25 else
                       'shared' if item['shared']>=.33 else 'ir' if item['ir']>=.33 else 'uncertain')
        data.append(item)
    # Different scales often report the same segment. Keep provenance but don't join duplicates.
    data.sort(key=lambda t:(not t['strict'],t['id'][0]=='M'))
    unique=[]
    for row in data:
        a=np.array(row['line'],float)
        row['duplicate']=next((r['id'] for r in unique if neighbors(a,np.array(r['line'],float),15,7,24)),None)
        if not row['duplicate']:
            unique.append(row)
    links=[]
    for i,t in enumerate(unique):
        a=np.array(t['line'],float)
        for b in unique[:i]:
            z=np.array(b['line'],float)
            if not neighbors(a,z):
                continue
            length,depth,support=bridge(im,a,z,min(t['r'],b['r']))
            links.append(dict(a=t['id'],b=b['id'],length=length,depth=depth,support=support))
    with (out/'audit.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)
    stats=json.loads((out/'spectral.json').read_text())
    print('Rows, unique, links',len(data),len(unique),links)
    for g in ['ir','shared','surface','dark','uncertain']:
        ids=[t['id'] for t in unique if t['group']==g]
        print(g,len(ids),ids[:12])
    payload=dict(items=unique,links=links,stats=stats)
    (out/'audit.js').write_text('const audit='+json.dumps(payload,allow_nan=False))
    for s in [2,5]:
        result=np.load(out/f'inverse{s}.npy',mmap_mode='r')
        save(out/f'inverse{s}.png',preview(result))
    (out/'index.html').write_text(Path(__file__).with_name('spectral.html').read_text(encoding='utf8'),encoding='utf8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','v5','v6','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
