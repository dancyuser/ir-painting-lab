"""Register IR brackets, compare repeatable dark strokes to a visible reference."""
import argparse
import csv
import shutil
from pathlib import Path

import cv2 as cv
import numpy as np
from ir import save, enhance
from calibration import load_profile


def read(path, flags=0):
    return cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), flags)


def features(a):
    small = cv.resize(a, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)
    kp, desc = cv.SIFT_create(4000, contrastThreshold=.015).detectAndCompute(enhance(small), None)
    return np.float32([k.pt for k in kp])*2, desc


def align(src, dst):
    p, a = src
    q, b = dst
    if a is None or b is None or len(b)<2:
        return None, 0
    pairs = [(m.queryIdx,m.trainIdx) for m,n in cv.BFMatcher().knnMatch(a,b,k=2)
             if m.distance < .74*n.distance]
    if len(pairs)<15:
        return None, 0
    i,j = np.array(pairs).T
    H, mask = cv.findHomography(p[i],q[j],cv.RANSAC,4)
    count = int(mask.sum()) if mask is not None else 0
    if count < 15 or count < .35*len(i):
        return None, count
    return H, count


def strokes(a):
    soft = cv.GaussianBlur(a,(0,0),2)
    return cv.morphologyEx(soft,cv.MORPH_BLACKHAT,
                           cv.getStructuringElement(cv.MORPH_ELLIPSE,(23,23)))


def detect(stack, visible):
    # Vote across captures, suppress edges seen in any visible channel.
    strength = np.median([strokes(a) for a in stack],axis=0)
    edges = np.maximum.reduce([cv.Canny(cv.GaussianBlur(c,(0,0),2),14,32)
                               for c in cv.split(visible)])
    strength[cv.dilate(edges,np.ones((19,19),'uint8'))>0] = 0
    strength[:35] = strength[-35:] = 0
    strength[:,:35] = strength[:,-35:] = 0
    mask = cv.morphologyEx((strength>=7).astype('uint8'),cv.MORPH_CLOSE,np.ones((5,5),'uint8'))
    _, labels, stats, _ = cv.connectedComponentsWithStats(mask)
    result = []
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if max(w,h)<26 or area<65:
            continue
        yy,xx = np.where(labels[y:y+h,x:x+w]==k)
        ratio = np.linalg.eigvalsh(np.cov([xx,yy]))
        if ratio[1]<4*ratio[0]:
            continue
        score = strength[yy+y,xx+x].mean()*np.sqrt(max(w,h))
        result.append((round(score,2),x,y,w,h))
    return sorted(result,reverse=True)


def warp(a, points, size):
    w,h = size
    corners = np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]])
    H = cv.getPerspectiveTransform(np.float32(points).reshape(4,2),corners)
    return cv.warpPerspective(a,H,size)


def calibrated_inputs(args, rgb):
    """Use the same corner convention for manual and calibrated inputs."""
    dimensions = None
    for key, path in [('ir', args.folder/(args.ref+'.png')), ('rgb', args.visible)]:
        profile = getattr(args, key+'_calibration', None)
        if profile:
            data = load_profile(profile, rgb if key == 'rgb' else read(path, 1))
            if dimensions is not None and dimensions != data['size_mm']:
                raise ValueError('Размеры картины в профилях ИК и RGB различаются')
            dimensions = data['size_mm']
            setattr(args, key, np.ravel(data['corners']))
    if args.size is None:
        args.size = [2156,1694]
        if dimensions:
            args.size = [max(2,round(2155*d/max(dimensions))+1) for d in dimensions]
    if min(args.size) < 2:
        raise ValueError('Слишком маленький размер результата')
    return dimensions


def main(args):
    root = args.folder
    ref = read(root/(args.ref+'.png'))
    rgb = read(args.visible,1)
    dims = calibrated_inputs(args, rgb)
    size = tuple(args.size)
    print('Visible',rgb.shape,flush=True)
    vis = warp(rgb,args.rgb,size)
    save(root/'visible.jpg',vis)
    target = features(ref)
    if not args.frames:
        with (root/'frames.csv').open() as f:
            rows = list(csv.DictReader(f))
        focal = next(r['mm'] for r in rows if r['id']==args.ref)
        pool = [r['id'] for r in rows if r['status']=='ok' and
                r['mm']==focal and r['id']!=args.ref and r['source']=='NEF']
        args.frames = [pool[i] for i in np.linspace(0,len(pool)-1,min(len(pool),12),dtype=int)]
    stack = []
    with (root/'registration.csv').open('w',newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['frame','inliers','coverage','used'])
        for name in [args.ref]+args.frames:
            a = read(root/(name+'.png'))
            H,n = align(features(a),target) if name!=args.ref else (np.eye(3),0)
            if H is None:
                writer.writerow([name,n,0,False])
                continue
            pts = cv.perspectiveTransform(np.float32(args.ir).reshape(1,4,2),np.linalg.inv(H))
            coverage = warp(np.ones_like(a)*255,pts,size).mean()/255
            writer.writerow([name,n,coverage,coverage>.999])
            if coverage>.999:
                b = warp(a,pts,size)
                save(root/('aligned-'+name+'.jpg'),b)
                stack.append(b)
    if len(stack)<3:
        raise ValueError('Need at least three full aligned views')
    median = np.median(stack,axis=0).astype('uint8')
    save(root/'median.png',median)
    save(root/'detail.jpg',enhance(median))
    marks = cv.cvtColor(median,cv.COLOR_GRAY2BGR)
    found = detect(stack,vis)
    with (root/'candidates.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        extra = ['x_mm','y_mm','width_mm','height_mm'] if dims else []
        writer.writerow(['rank','score','x','y','width','height',*extra])
        for i,row in enumerate(found,1):
            mm = []
            if dims:
                step = np.array(dims)/(np.array(size)-1)
                mm = np.round(np.array(row[1:])*np.tile(step,2), 5)
            writer.writerow([i,*row,*mm])
            if i<=15:
                _,x,y,w,h = row
                cv.rectangle(marks,(x-6,y-6),(x+w+6,y+h+6),(0,190,255),3)
                cv.putText(marks,str(i),(x-5,y-10),0,.85,(0,190,255),2)
    save(root/'marks.jpg',marks)
    shutil.copyfile(Path(__file__).with_name('viewer.html'),root/'index.html')
    save(root/'preview.jpg',cv.resize(marks,None,fx=.5,fy=.5,interpolation=cv.INTER_AREA))
    print(len(stack),'aligned',len(found),'regions')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('visible',type=Path)
    p.add_argument('ref')
    p.add_argument('frames',nargs='*')
    p.add_argument('--size',type=int,nargs=2)
    for flag in ('--ir','--rgb'):
        source = p.add_mutually_exclusive_group(required=True)
        source.add_argument(flag,type=float,nargs=8)
        source.add_argument(flag+'-calibration',type=Path)
    main(p.parse_args())
