"""Calibrate a lens using independent checkerboard exposures; export rectified copies."""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def fit(samples, board, shape):
    if len(samples)<8 or min(board)<3:
        raise ValueError('Нужно минимум восемь разных видов шахматной доски')
    objects = np.zeros((np.prod(board),3),np.float32)
    objects[:,:2] = np.mgrid[:board[0],:board[1]].T.reshape(-1,2)
    rms,K,D,rv,tv = cv.calibrateCamera([objects]*len(samples),samples,shape[::-1],None,None,
                                      flags=cv.CALIB_FIX_K3)
    residual = [float(np.linalg.norm(cv.projectPoints(objects,r,t,K,D)[0]-p,axis=-1).mean())
                for p,r,t in zip(samples,rv,tv)]
    if not np.isfinite(rms) or rms>1 or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError('Слишком большая ошибка калибровки объектива')
    return dict(shape=shape,K=K.tolist(),distortion=D.ravel().tolist(),rms_px=rms,view_errors=residual)


def rectify(image, model):
    if list(image.shape[:2])!=list(model['shape']):
        raise ValueError('Профиль объектива для другого разрешения')
    return cv.undistort(image,np.array(model['K']),np.array(model['distortion']))


def run(paths,board,profile,out):
    def read(path):
        a = cv.imdecode(np.frombuffer(path.read_bytes(),np.uint8),cv.IMREAD_COLOR)
        if a is None:
            raise ValueError(str(path))
        return a
    if board:
        samples=[]
        shape=None
        for path in paths:
            gray=cv.cvtColor(read(path),cv.COLOR_BGR2GRAY)
            if shape and shape!=gray.shape:
                raise ValueError('Разные разрешения')
            shape=gray.shape
            ok,p=cv.findChessboardCornersSB(gray,board)
            if ok:
                samples.append(p)
        model=fit(samples,board,shape)
        with profile.open('x',encoding='utf8') as file:
            json.dump(model,file,indent=2)
    else:
        if not out:
            raise ValueError('Укажите каталог --out')
        model=json.loads(profile.read_text(encoding='utf8'))
        out.mkdir(exist_ok=True,parents=True)
        for path in paths:
            image=rectify(read(path),model)
            with (out/(path.name+'.png')).open('xb') as f:
                f.write(cv.imencode('.png',image)[1].tobytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paths',nargs='+',type=Path)
    p.add_argument('--board',nargs=2,type=int)
    p.add_argument('--profile',required=True,type=Path)
    p.add_argument('--out',type=Path)
    run(**vars(p.parse_args()))
