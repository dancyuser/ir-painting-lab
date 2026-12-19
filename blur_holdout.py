"""Fresh straight probes. Approximate optical attenuation BEFORE the search and verification."""
from pathlib import Path
import argparse
import csv
import cv2 as cv
import numpy as np
from probe import signals,attenuation
import scale_search


def run(root,geo,v4,v6,out):
    trial=out/'holdout'
    trial.mkdir(exist_ok=True,parents=True)
    image=np.load(root/'mosaic.npy',mmap_mode='r')
    rows=list(signals(image.shape,seed=6589))
    with (v6/'blur-curves.csv').open() as f:
        sigma=float(next(csv.DictReader(f))['sigma'])
    with (trial/'truth.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    mask=cv.GaussianBlur(attenuation(image.shape,rows),(0,0),sigma)
    np.save(trial/'mask.npy',mask)
    np.save(trial/'mosaic.npy',image*(1-mask))
    scale_search.run(root,geo,v4,trial,trial,True)
    scale_search.compare(trial,trial,actual=out/'real')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('root','geo','v4','v6','out'):
        parser.add_argument(k,type=Path)
    cv.setNumThreads(3)
    run(**vars(parser.parse_args()))
