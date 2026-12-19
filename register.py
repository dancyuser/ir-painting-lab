"""Register a full series, including partial views, using bridges and local ECC."""
import argparse
import csv
from pathlib import Path
import cv2 as cv
import numpy as np
from compare import align, features, read, save, enhance
from calibration import load_profile

SIZE = (2156,1694)


def refine(base, moving):
    # Euclidean residual only. Keep a correction only if masked NCC improves.
    valid = cv.erode((moving>2).astype('uint8'),np.ones((25,25),'uint8'))
    def band(a):
        return cv.GaussianBlur(a,(0,0),2).astype('f')-cv.GaussianBlur(a,(0,0),12)
    a,b = map(band,(base,moving))
    ident = np.eye(2,3,dtype='f')
    try:
        before = cv.computeECC(a,b,valid)
        _,M = cv.findTransformECC(a,b,ident.copy(),cv.MOTION_EUCLIDEAN,
                                   (3,20,.0001),valid,5)
        if abs(M[0,1])<.008 and np.max(abs(M[:,2]))<16:
            fixed = cv.warpAffine(b,M,SIZE,flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            if cv.computeECC(a,fixed,valid)>before:
                return np.linalg.inv(np.vstack([M,[0,0,1]]))
    except cv.error:
        pass
    return np.eye(3)


def run(root,out,ref,points,bridges):
    out.mkdir(exist_ok=True,parents=True)
    def load(name):
        return read(root/(name+'.png'))
    target = load(ref)
    w,h = SIZE
    T = cv.getPerspectiveTransform(np.float32(points).reshape(4,2),
                                    np.float32([[0,0],[w-1,0],[w-1,h-1],[0,h-1]]))
    base = cv.warpPerspective(target,T,SIZE)
    anchors = {ref:(features(target),T)}
    with (root/'frames.csv').open() as f:
        rows = {r['id']:r for r in csv.DictReader(f)}
    with (out/'geometry.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('id mm anchor inliers coverage left_right status'.split())
        for name in dict.fromkeys([ref,*bridges,*rows]):
            row = rows[name]
            mm = row['mm']
            if row['status']!='ok':
                writer.writerow([name,mm,'',0,0,0,row['status']])
                continue
            a = load(name)
            feat = features(a)
            choices = []
            for key,(dst,transform) in anchors.items():
                H,n = align(feat,dst)
                if H is not None:
                    choices.append((n,key,transform@H))
                if n>=120 and H is not None:
                    break
            if not choices:
                writer.writerow([name,mm,'',0,0,0,'failed'])
                continue
            n,key,H = max(choices,key=lambda v:v[0])
            H = refine(base,cv.warpPerspective(a,H,SIZE))@H
            valid = cv.warpPerspective(np.full_like(a,255),H,SIZE)>254
            b = cv.warpPerspective(a,H,SIZE)
            balance = np.log((b[:, :450].mean()+1)/(b[:, -450:].mean()+1))
            status = 'ok' if valid.mean()>.35 else 'failed'
            writer.writerow([name,mm,key,n,round(valid.mean(),4),round(balance,3),status])
            print(name,n,round(valid.mean(),3),round(balance,2),status,flush=True)
            f.flush()
            if status=='ok':
                if name in bridges:
                    anchors[name]=(feat,H)
                np.save(out/(name+'.npy'),H)
                save(out/(name+'.png'),np.where(valid,np.maximum(b,1),0).astype('uint8'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('ref')
    p.add_argument('points',type=float,nargs='*')
    p.add_argument('--calibration',type=Path)
    p.add_argument('--bridges',nargs='*',default=[])
    args = vars(p.parse_args())
    profile = args.pop('calibration')
    if profile and not args['points']:
        image = read(args['root']/(args['ref']+'.png'), 1)
        args['points'] = load_profile(profile, image)['corners']
    elif profile or len(args['points']) != 8:
        p.error('Укажите восемь координат или --calibration')
    run(**args)
