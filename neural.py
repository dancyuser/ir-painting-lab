"""Tiled dense inference using DirectML with per-run execution evidence."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from compare import read, save, enhance


def session(path, device, out):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    opts.enable_mem_pattern = False
    opts.enable_profiling = True
    opts.profile_file_prefix = str(out/'profile')
    provider = 'DmlExecutionProvider'
    if provider not in ort.get_available_providers():
        raise RuntimeError('Install onnxruntime-directml in a clean environment')
    net = ort.InferenceSession(path.read_bytes(),opts,providers=[(provider,{'device_id':device})])
    if net.get_providers()[0]!=provider:
        raise RuntimeError('DirectML unavailable')
    return net


def tiled(a, predict, height=480, width=640, pad=40):
    h,w = a.shape[:2]
    image = cv.copyMakeBorder(a,pad,height,pad,width,cv.BORDER_REFLECT)
    result = np.zeros((h,w),'uint8')
    for y in range(0,h,height-2*pad):
        for x in range(0,w,width-2*pad):
            tile = image[y:y+height,x:x+width]
            dest = result[y:y+height-2*pad,x:x+width-2*pad]
            dest[:] = predict(tile)[pad:pad+dest.shape[0],pad:pad+dest.shape[1]]
    return result


def edges(net,a):
    def predict(tile):
        blob = cv.dnn.blobFromImage(tile,mean=(103.5,116.2,123.6))
        logits = net.run(None,{'img':blob})
        maps = [cv.normalize(1/(1+np.exp(-np.clip(t.squeeze(),-50,50))),None,0,255,cv.NORM_MINMAX)
                for t in logits]
        return np.mean(maps,axis=0)
    return tiled(a,predict)


def evidence(net,out,name):
    from collections import Counter
    profile = Path(net.end_profiling())
    counts = Counter(x['args']['provider'] for x in json.loads(profile.read_text())
                     if 'provider' in x.get('args',{}))
    print(counts,flush=True)
    (out/(name+'.json')).write_text(json.dumps(counts))
    if not counts['DmlExecutionProvider']:
        raise RuntimeError('Missing DML kernel events')


def run(root,out,model,device):
    if hashlib.sha1(model.read_bytes()).hexdigest()!='f86f2d32c3cf892771f76b5e6b629b16a66510e9':
        raise ValueError('Expected OpenCV Zoo DexiNed 2024sep')
    out.mkdir(exist_ok=True,parents=True)
    net = session(model,device,out)
    save(out/'rgb-edge.png',edges(net,read(root/'visible.jpg',1)))
    evidence(net,out,'dexined')
    with (root/'frames.csv').open() as f:
        for row in csv.DictReader(f):
            if row['status']!='ok':
                continue
            name = row['id']
            a = enhance(read(root/(name+'.png')))
            if float(row['mm'])<80:
                a = cv.resize(a,(1600,1064),interpolation=cv.INTER_AREA)
            b = edges(net,cv.cvtColor(a,cv.COLOR_GRAY2BGR))
            save(out/(name+'-edge.png'),b)
            print(name,b.shape,round(b.mean(),2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','out','model'):
        p.add_argument(arg,type=Path)
    p.add_argument('--device',type=int,default=0)
    run(**vars(p.parse_args()))
