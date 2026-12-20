"""Register a full series, including partial views, using bridges and local ECC."""
import argparse
import csv
import json
from pathlib import Path
import cv2 as cv
import numpy as np
from compare import align, features, read, save, enhance
from calibration import identity, load_profile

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


def hybrid(root, out, series, visible=None):
    """Use the calibrated series as the global solution, then refine each IR view."""
    report = json.loads(series.read_text(encoding='utf8'))
    frames = report['frames']
    ref = report['base']
    size = np.asarray(report['size_mm'], dtype=float)
    if size.shape != (2,) or not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError('Invalid physical dimensions')
    scale = np.diag([*(np.subtract(SIZE, 1)/size), 1])

    def load(path):
        record = frames[path.name]
        image = read(path, 1)
        if identity(image) != record['sha256']:
            raise ValueError('Calibration image mismatch: '+path.name)
        matrix = scale @ np.asarray(record['pixel_to_mm'], dtype=float)
        if not np.isfinite(matrix).all() or np.linalg.matrix_rank(matrix) != 3:
            raise ValueError('Invalid transform: '+path.name)
        return image, matrix

    with (root/'frames.csv').open() as f:
        rows = list(csv.DictReader(f))
    names = {r['id']+'.png' for r in rows if r['status']=='ok'}
    if ref not in names or frames[ref]['status']!='full':
        raise ValueError('A full IR reference from frames.csv is required')
    for name in names | ({visible.name} if visible else set()):
        if 'pixel_to_mm' not in frames.get(name, {}):
            raise ValueError('Missing or rejected calibration: '+name)
    if (out/'geometry.csv').exists() or any(out.glob('*.npy')):
        raise ValueError('Use a new registration directory')
    image, T = load(root/ref)
    base = cv.warpPerspective(cv.cvtColor(image, cv.COLOR_BGR2GRAY), T, SIZE)
    out.mkdir(exist_ok=True, parents=True)
    results = []
    for row in rows:
        name = row['id']
        if row['status'] != 'ok':
            results.append([name,row['mm'],'',0,0,0,row['status']])
            continue
        key = name+'.png'
        image, T = load(root/key)
        gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
        if key != ref:
            T = refine(base, cv.warpPerspective(gray, T, SIZE)) @ T
        warped = cv.warpPerspective(gray,T,SIZE)
        balance = np.log((warped[:,:450].mean()+1)/(warped[:,-450:].mean()+1))
        np.save(out/(name+'.npy'), T)
        save(out/key, warped)
        results.append([name,row['mm'],ref,frames[key]['matches'],frames[key]['coverage'],
                        round(balance,3),'ok'])
    if visible:
        rgb, T = load(visible)
        save(out/'visible.png', cv.warpPerspective(rgb, T, SIZE))
    with (out/'geometry.csv').open('w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow('id mm anchor inliers coverage left_right status'.split())
        writer.writerows(results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('ref', nargs='?', help='Explicit reference for manual registration')
    p.add_argument('--series', type=Path, help='Hybrid calibration, default ROOT/series.json')
    p.add_argument('--visible', type=Path, help='Visible image included in the calibrated series')
    p.add_argument('points',type=float,nargs='*')
    p.add_argument('--calibration',type=Path)
    p.add_argument('--bridges',nargs='*',default=[])
    args = vars(p.parse_args())
    profile = args.pop('calibration')
    series = args.pop('series')
    visible = args.pop('visible')
    if args['ref'] is None:
        if profile or args['bridges']:
            p.error('Manual calibration and bridges require an explicit reference')
        series = series or args['root']/'series.json'
        if not series.is_file():
            p.error('Provide series.json from series_bounds.py via --series')
        cv.setNumThreads(5)
        hybrid(args['root'], args['out'], series, visible)
        raise SystemExit(0)
    if series or visible:
        p.error('Omit the manual reference when using --series or --visible')
    if profile and not args['points']:
        image = read(args['root']/(args['ref']+'.png'), 1)
        args['points'] = load_profile(profile, image)['corners']
    elif profile or len(args['points']) != 8:
        p.error('Укажите восемь координат или --calibration')
    run(**args)
