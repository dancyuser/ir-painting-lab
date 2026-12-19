"""Compare registered, dark-corrected linear averages of both / left / right light."""
import argparse
from pathlib import Path
import numpy as np


def compare(both,left,right,white):
    if both.ndim!=2 or not (both.shape==left.shape==right.shape):
        raise ValueError('Expected three aligned planes of identical shape')
    if not np.isfinite(white) or white<=0:
        raise ValueError('Specify the clipping level in input units')
    both,left,right=(np.asarray(x,dtype='f') for x in (both,left,right))
    valid=np.ones(both.shape,bool)
    for a in (both,left,right):
        valid&=np.isfinite(a)&(a>=0)&(a<white)
    total=left+right
    valid&=(total>.01*white)&(both>.01*white)
    def ratio(num,den):
        return np.divide(num,den,out=np.full_like(num,np.nan),where=valid)
    return dict(valid=valid,direction=ratio(left-right,total),
                residual=ratio(both-total,both+total))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('both','left','right','output'):
        p.add_argument(key,type=Path)
    p.add_argument('--white',type=float,required=True)
    args=p.parse_args()
    data=compare(*(np.load(x,mmap_mode='r') for x in (args.both,args.left,args.right)),args.white)
    np.savez_compressed(args.output,**data)
