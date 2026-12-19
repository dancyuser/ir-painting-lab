"""Estimate one physical coordinate system for multiple views of one flat work."""
import argparse
import json
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
from boundary import Frame, geometry, match, preview, rescale
from calibration import corners, identity, project, transform, uncertainty_grid
from ir import decode, normalize


def priority(f):
    # Prefer broad, evenly lit views with detail in both halves.
    h,w = f.gray.shape
    means = [np.mean(part) for part in np.array_split(f.gray[h//5:4*h//5,w//5:4*w//5],2,axis=1)]
    balance = min(means)/max(1,max(means))
    area = cv.contourArea(f.local[0].astype('f'))/(h*w)
    return balance*area**.5*f.local[1]**.5


def reference(frames):
    pool = sorted((f for f in frames if f.local),key=lambda f:-priority(f))
    if not pool:
        raise ValueError('Нет надёжного общего плана')
    for base in pool[:4]:
        proposals = [base.local[0]]
        names = [base.name]
        for f in pool[:20]:
            if f is base:
                continue
            link = match(f,base)
            if link is None:
                continue
            mapped = project(link[0], f.local[0])
            proposals.append(np.roll(mapped,-mapped.sum(axis=1).argmin(),axis=0))
            names.append(f.name)
        p = np.asarray(proposals)
        d = np.linalg.norm(p[:,None]-p[None,:],axis=3).max(axis=2)
        agree = d < .016*min(base.gray.shape)
        votes = agree[agree.sum(axis=1).argmax()]
        if votes.sum()>=3 and votes.mean()>.5:
            selected = p[votes]
            q = np.median(selected,axis=0)
            spread = float(np.median(np.linalg.norm(selected-q,axis=2)))
            return base,q,max(spread,1.),list(np.array(names)[votes])
    raise ValueError('Нет согласия минимум трёх общих планов')


def assess(frame, q, sigma, count, via, size):
    """Allow projection outside the image only for registered fragments."""
    try:
        corners(q)
    except ValueError:
        return None
    if geometry(q,size)>1.5:
        return None
    h,w = frame.gray.shape
    box = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    area = cv.contourArea(q.astype('f'))
    coverage = cv.intersectConvexConvex(q.astype('f'),box)[0]/area
    if coverage < .12 or area < .1*h*w or sigma>.018*min(w,h):
        return None
    margin = float(np.minimum(q,[w-1,h-1]-q).min())
    state = 'fragment' if coverage<.97 else 'review' if margin<0 else 'full'
    p = rescale(q,frame.gray.shape,frame.shape)
    return dict(status=state,corners=p.tolist(),coverage=float(coverage),
                sigma_px=float(sigma*max(frame.shape[:2])/max(h,w)),matches=count,via=via,
                pixel_to_mm=transform(p,size).tolist())


def solve(frames,size):
    if min(size)<=0 or not np.isfinite(size).all():
        raise ValueError('Нужны положительные размеры')
    cv.setRNGSeed(17)
    base,q,spread,names = reference(frames)
    if (np.ptp(q[:,0])>np.ptp(q[:,1])) != (size[0]>size[1]):
        raise ValueError('Размеры должны соответствовать ориентации опорного кадра')
    result = {}
    bridges = [(base,q,spread)]
    ordered = sorted(frames,key=lambda f:f is not base)
    for f in ordered:
        local = None if f.local is None else rescale(f.local[0],f.gray.shape,f.shape).tolist()
        record = None
        if f is base:
            record = assess(f,q,spread,0,'consensus',size)
        else:
            for anchor,quad,noise in bridges:
                link = match(anchor,f)
                if link is None:
                    continue
                H,n,err = link
                mapped = project(H,quad)
                ratio = np.sqrt(abs(cv.contourArea(mapped.astype('f')))/cv.contourArea(quad.astype('f')))
                sigma = np.hypot(noise*ratio,err*(1+10/np.sqrt(n)))
                record = assess(f,mapped,sigma,n,anchor.name,size)
                if record:
                    break
        if record and record['status']=='full' and f is not base and record['via']==base.name:
            if len(bridges)<6 and (n<220 or len(bridges)==1):
                bridges.append((f,mapped,sigma))
        result[f.name] = dict(record or {'status':'reject'},local=local,
                              local_score=f.local[1] if f.local else None)
    return dict(size_mm=list(size),base=base.name,consensus=names,frames=result)


def from_bytes(name, data, prepared):
    raw = Path(name).suffix.lower()=='.nef'
    if not raw and not prepared:
        image = cv.imdecode(np.frombuffer(data,np.uint8),cv.IMREAD_COLOR)
        if image is None:
            raise ValueError(name)
        return image
    a = decode(data,raw)
    if not raw:
        a = cv.resize(a,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA)/255
    b,_ = normalize(a)
    if b is None:
        b = np.clip(a*255,0,255).astype('uint8')
    return cv.cvtColor(b,cv.COLOR_GRAY2BGR)


def inputs(paths, jpeg):
    for path in paths:
        if path.suffix.lower()!='.zip':
            yield path.name,from_bytes(path.name,path.read_bytes(),False)
            continue
        with zipfile.ZipFile(path) as z:
            groups = {}
            for member in z.namelist():
                f = Path(member)
                ext = f.suffix.lower()
                if ext not in ('.jpg','.jpeg','.nef') or (jpeg and ext=='.nef'):
                    continue
                if ':' in f.name or ext in groups.setdefault(f.stem,{}):
                    raise ValueError('Недопустимое или повторное имя '+f.name)
                groups[f.stem][ext]=member
            for stem,choices in sorted(groups.items()):
                member = next(choices[e] for e in ('.nef','.jpg','.jpeg') if e in choices)
                name = Path(member).name if jpeg else stem+'.png'
                yield name,from_bytes(member,z.read(member),not jpeg)


def export(frames,hashes,report,out):
    out.mkdir(exist_ok=True,parents=True)
    if any(out.glob('*.calibration.json')) or (out/'series.json').exists():
        raise ValueError('Выберите новый каталог результатов')
    size=report['size_mm']
    for f in frames:
        r=report['frames'][f.name]
        r.update(sha256=hashes[f.name],shape=f.shape)
        if r['status']=='full':
            sigma=[.5,.5,r['sigma_px'],1]
            grid=uncertainty_grid(r['corners'],size,sigma)
            profile=dict(r,version=1,size_mm=size,sigma=sigma,position_sigma_mm=grid.tolist())
            (out/(f.name+'.calibration.json')).write_text(json.dumps(profile,indent=2),encoding='utf8')
    (out/'series.json').write_text(json.dumps(report,indent=2),encoding='utf8')


def run(paths,size,out,jpeg=False):
    if min(size)<=0 or not np.isfinite(size).all():
        raise ValueError('Нужны положительные размеры')
    frames,hashes = [],{}
    cv.setNumThreads(4)
    for name,image in inputs(paths,jpeg):
        if name in hashes:
            raise ValueError('Повтор имени '+name)
        hashes[name]=identity(image)
        frames.append(Frame.build(name,image.shape,preview(image),size))
    export(frames,hashes,solve(frames,size),out)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--mm',nargs=2,type=float,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--jpeg',action='store_true',help='Use original JPEGs from ZIP instead of NEF')
    args=parser.parse_args()
    cv.setNumThreads(4)
    run(args.paths,args.mm,args.out,args.jpeg)
