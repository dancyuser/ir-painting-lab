"""Stratify supporting views and compare with visible-light profiles."""
import argparse
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from profiles import samples,extract,read,save


def visible_check(items,img):
    lines=np.float32([x['line'] for x in items])
    radii=np.float32([x['r'] for x in items])
    # Allow several pixels of RGB registration error. Check each colour channel.
    d=lines[:,2:]-lines[:,:2]
    normal=d[:,::-1]*[-1.,1.]/np.linalg.norm(d,axis=1)[:,None]
    scores=[]
    for dx in (-15,-10,-5,0,5,10,15):
        pts=samples(lines+np.tile(normal*dx,(1,2)),radii)/2.75
        channels=[]
        for c in cv.split(img):
            v=extract(cv.GaussianBlur(c,(0,0),1.3),pts).astype('f').mean(-1)
            # Allow a boundary of either polarity, including a single large step.
            amplitude=np.ptp(v,axis=2)
            channels.append(np.median(amplitude/np.maximum(55,v.max(axis=2)),axis=1))
        scores.append(np.max(channels,axis=0))
    return np.max(scores,axis=0)


def evaluate(item):
    eligible=[r for r in item['frames'] if r[3]=='valid']
    fractions=[]
    for k in ('85','F','L','R'):
        rows=[x for x in eligible if x[2]==k]
        yes=sum(x[6] for x in rows)
        item[k]=[yes,len(rows)]
        fractions.append(yes/max(1,len(rows)))
    item['views']=len(set(x[1] for x in eligible if x[2]=='85' and x[6]))
    differences=[x[5]-max(x[7]) for x in eligible if x[7] and x[2]!='85']
    item['margin']=float(np.median(differences)) if differences else 0
    flags=[]
    if item['visible']>=.25 or item['rgb']>=.15:
        flags.append('rgb')
    if item['views']<2 or item['85'][0]<3 or fractions[0]<.6:
        flags.append('coverage')
    if any(item[k][1]<3 for k in ('F','L','R')) or min(fractions[1:])<.5:
        flags.append('light')
    if item['margin']<.025:
        flags.append('background')
    item['flags']=flags
    item['priority']=float(item['score']*min(fractions)*max(0,item['margin'])/(.1+item['rgb']))
    return item


def run(root,out,preview=None):
    items=json.loads((out/'profiles.json').read_text())
    vis=read(root/'visible.png',1)
    for i,(item,level) in enumerate(zip(items,visible_check(items,vis)),1):
        item.update(id=i,rgb=float(level))
        evaluate(item)
    items.sort(key=lambda x:(bool(x['flags']),len(x['flags']),-x['priority'],-x['score']))
    with (out/'regions.csv').open('w',newline='') as f,(out/'evidence.csv').open('w',newline='') as raw:
        regions,frames=csv.writer(f),csv.writer(raw)
        regions.writerow('id x1 y1 x2 y2 radius rgb_fraction rgb_contrast dexined margin views hit85 n85 hitF nF hitL nL hitR nR flags'.split())
        frames.writerow('id frame bracket kind status focus contrast hit controlA controlB'.split())
        for it in items:
            regions.writerow([it['id'],*it['line'],it['r'],it['visible'],it['rgb'],it['edge'],it['margin'],
                              it['views'],*sum((it[k] for k in ('85','F','L','R')),[]),','.join(it['flags'])])
            for row in it['frames']:
                frames.writerow([it['id'],*row[:-1],*(row[-1]+[None,None])[:2]])
    marks=cv.cvtColor(read(preview or out/'ir.png'),cv.COLOR_GRAY2BGR)
    shortlisted=[x for x in items if not x['flags']]
    print(len(items),'screened',len(shortlisted),'passed')
    for it in items:
        if it['flags']:
            color=(0,180,255) if it['flags']==['light'] else (186,163,106)
            cv.circle(marks,tuple(map(round,it['mid'])),20,color,5)
    for it in shortlisted:
        x,y=map(round,it['mid'])
        print(it['id'],x,y,it['85'],it['F'],it['L'],it['R'],round(it['rgb'],3),round(it['margin'],3))
        cv.circle(marks,(x,y),95,(0,199,255),8)
        cv.putText(marks,str(it['id']),(x+70,y-60),0,2.6,(0,199,255),7)
    save(out/'marked.jpg',marks)
    save(out/'overview.jpg',cv.resize(marks,(1080,849),interpolation=cv.INTER_AREA))
    data=json.dumps(items,ensure_ascii=True,allow_nan=False,separators=(',',':')).replace('<','\\u003c')
    (out/'data.js').write_text('const items='+data,encoding='utf-8')
    if preview is not None:
        return
    report=Path(__file__).with_name('strokes.html').read_text(encoding='utf-8')
    (out/'index.html').write_text(report.replace('<h1>Проверка штрихов</h1>',
        f'<h1>Проверка штрихов</h1><strong>Прошли отбор {len(shortlisted)} из {len(items)}</strong>'),encoding='utf-8')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','out'):
        p.add_argument(key,type=Path)
    run(**vars(p.parse_args()))
