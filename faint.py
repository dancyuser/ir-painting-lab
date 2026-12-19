"""Search for extended, shallow dark valleys independently of the edge network."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from profiles import read, samples, extract, inspect
import rank_strokes


def search(image, valid, cutoff=.012):
    # Search in log intensity. Two adjacent half segments must each
    # have brighter flanks on BOTH sides. This suppresses step edges.
    h,w=image.shape
    src=np.log(np.maximum(1.,image))
    angle_step=7.5
    peaks=[]
    for deg in np.arange(0,180,angle_step):
        for y in range(0,h,640):
            for x in range(0,w,640):
                center=(x+320,y+320)
                M=cv.getRotationMatrix2D(center,deg,1)
                M[:,2]+=np.array([510,510])-center
                patch=cv.warpAffine(src,M,(1020,1020),borderMode=cv.BORDER_REFLECT)
                best=np.zeros((960,960),'f')
                radii=np.zeros_like(best,'uint8')
                for r,k in [(3,1),(6,3),(11,5),(18,9)]:
                    avg=cv.blur(patch,(24,k))
                    valley=np.minimum(avg[30-r:990-r],avg[30+r:990+r])-avg[30:990]
                    score=np.minimum(valley[:,18:978],valley[:,42:1002])
                    radii[score>best]=r
                    np.maximum(best,score,out=best)
                maxima=cv.dilate(best,np.ones((21,21),'uint8'))
                iy,ix=np.where((best>=cutoff)&(best==maxima))
                xy=np.stack([ix+30,iy+30],axis=1)@M[:,:2]+center-np.array([510,510])@M[:,:2]
                keep=(np.abs(xy-center)<320).all(1)&(xy>120).all(1)&(xy<[w-120,h-120]).all(1)
                for j in np.flatnonzero(keep):
                    px,py=np.rint(xy[j]).astype(int)
                    if valid[py,px]:
                        peaks.append((float(best[iy[j],ix[j]]),px,py,float(deg),int(radii[iy[j],ix[j]])))
        print('angle',deg,len(peaks),flush=True)
    occupied=np.zeros((h,w),'uint8')
    selected=[]
    for score,x,y,deg,r in sorted(peaks,reverse=True):
        if occupied[y,x]:
            continue
        a=np.deg2rad(deg)
        vec=24*np.array([np.cos(a),np.sin(a)])
        mid=np.array([x,y])
        line=np.r_[mid-vec,mid+vec]
        if not extract(valid,samples(line[None],np.array([r]))).all():
            continue
        cv.circle(occupied,(x,y),40,1,-1)
        selected.append(dict(line=line.tolist(),mid=mid.tolist(),r=r,score=score,edge=None))
    return selected


def run(root,geo,v4,out,simulation=None):
    src=simulation or root
    out.mkdir(exist_ok=True,parents=True)
    valid=np.uint8((read(root/'global-only.png')==0)&(read(root/'coverage.png')>=3))
    selected=search(np.load(src/'mosaic.npy',mmap_mode='r'),valid)
    print('proposals',len(selected),flush=True)
    if not selected:
        raise ValueError('No valleys')
    vis=read(v4/'visible-mask.png')
    for item in selected:
        pts=samples(np.array([item['line']]),np.array([item['r']]))[:,:,1,1]/2.75
        item['visible']=float(np.mean(extract(vis,pts)>.42*255))
    (out/'candidates.json').write_text(json.dumps(selected))
    mask=np.load(src/'mask.npy') if simulation else None
    # Keep remap rows below OpenCV's signed 16-bit limit.
    if len(selected)>10000:
        raise ValueError('Too many peaks for profile verification')
    inspect(root,geo,out,selected,mask)
    rank_strokes.run(root,out,preview=src/'mosaic.png' if not simulation else src/'legacy'/'ir.png')
    if not simulation:
        review(root,geo,v4,out)


def review(root,geo,v4,out):
    import proofs
    items=json.loads((out/'data.js').read_text().removeprefix('const items='))
    accepted=[item for item in items if not item['flags']]
    if not accepted:
        return
    # A dark RGB reference weakens a negative comparison. Do not change
    # the benchmark decision after the fact, flag it separately for review.
    gray=read(root/'visible.png')
    for item in accepted:
        x,y=np.rint(np.array(item['mid'])/2.75).astype(int)
        item['visible_tone']=int(np.median(gray[y-12:y+13,x-12:x+13]))
    print('Low RGB signal',sum(x['visible_tone']<45 for x in accepted),flush=True)
    proofs.build(root,geo,out,accepted)
    (out/'accepted.js').write_text('const items='+json.dumps(accepted))
    html=Path(__file__).with_name('strokes.html').read_text(encoding='utf8')
    html=html.replace('data.js','accepted.js').replace('k=t.id-1','k=items.indexOf(t)')
    html=html.replace("'ir.png'","'../v4/ir.png'").replace("'agreement.png'","'../v4/agreement.png'")
    html=html.replace('Проверка штрихов',f'Направленный поиск · {len(accepted)} из {len(items)}')
    html=html.replace('DexiNed · два масштаба','Для сравнения · DexiNed')
    html=html.replace('Все участки','Прошедшие участки')
    html=html.replace("+' · x,y '", '''+(item.visible_tone<45?' · Тёмное фото телефона, видимые линии могут теряться':'')+' · x,y ' ''')
    html=html.replace(" if(k==='one')", " if(k==='dim')return t.visible_tone<45\n if(k==='lit')return t.visible_tone>=45\n if(k==='one')")
    html=html.replace("one:'Только", "lit:'Светлее в цвете',dim:'Тёмные в цвете',one:'Только")
    (out/'index.html').write_text(html,encoding='utf8')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','v4','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--simulation',type=Path)
    run(**vars(parser.parse_args()))
