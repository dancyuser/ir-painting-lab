"""NIR-only processing at photosite resolution, without colour interpolation."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import numpy as np
import rawpy


def measure(raw):
    a = raw.raw_image_visible
    if raw.raw_pattern is None or raw.raw_pattern.shape != (2,2):
        raise ValueError("Expected a 2x2 Bayer pattern")
    limits = raw.camera_white_level_per_channel or [raw.white_level]*4
    planes = []
    for y,x in np.ndindex(2,2):
        c = int(raw.raw_pattern[y,x])
        black = raw.black_level_per_channel[c]
        white = limits[c] or raw.white_level
        b = a[y::2,x::2]
        sample = b[::5,::5]
        p50,p99 = np.percentile(sample,[50,99])
        planes.append([y,x,c,black,white,raw.white_level,p50,p99,
                       np.count_nonzero(b>=white),np.count_nonzero(b>=raw.white_level),b.size])
    return planes


def linear(raw,planes):
    # Approximate monochromatic illumination. Estimate relative CFA sensitivities
    # from broad midtone areas, preserving the physical samples at native pitch.
    a = raw.raw_image_visible
    result = np.empty(a.shape,np.uint16)
    for y,x,c,black,white,limit,p50,p99,*_ in planes:
        b = a[y::2,x::2]
        gain = (planes[0][7]-planes[0][3])/max(1,p99-black)
        values = np.clip((b.astype('f')-black)*gain*8,0,65534)
        values[b>=white] = 65535
        result[y::2,x::2] = values
    return result


def convert(archive,frames,out):
    out.mkdir(parents=True,exist_ok=True)
    with frames.open() as f:
        table={r['id']:r for r in csv.DictReader(f)}
    with zipfile.ZipFile(archive) as z,(out/'sensor.csv').open('w',newline='') as log:
        w=csv.writer(log)
        w.writerow('id y x cfa black white limit p50 p99 at_white at_limit count'.split())
        for path in sorted(z.namelist()):
            name=Path(path).stem
            if Path(path).suffix.lower()!='.nef':
                continue
            if not name or ':' in name:
                raise ValueError(path)
            with rawpy.imread(io.BytesIO(z.read(path))) as raw:
                planes=measure(raw)
                w.writerows([[name,*p] for p in planes])
                if table[name]['status']=='ok':
                    np.save(out/(name+'.npy'),linear(raw,planes))
                print(name,sum(p[9] for p in planes),flush=True)
                log.flush()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('archive','frames','out'):
        p.add_argument(k,type=Path)
    convert(**vars(p.parse_args()))
