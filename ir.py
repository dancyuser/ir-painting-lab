"""Batch processing for reflected near-IR images of a single flat artwork."""
import argparse
import csv
import io
import zipfile
from pathlib import Path

import cv2 as cv
import numpy as np
import rawpy
from PIL import Image

cv.setNumThreads(4)


def decode(data, raw):
    if not raw:
        return cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_GRAYSCALE)
    with rawpy.imread(io.BytesIO(data)) as r:
        # Integrate a complete Bayer cell. Avoid colour interpolation and WB.
        a = r.raw_image_visible
        h, w = np.array(a.shape) // 2
        a = a[:2*h, :2*w]
        black = np.mean(r.black_level_per_channel)
        level = cv.resize(a.astype('f'), (w, h), interpolation=cv.INTER_AREA)
        return np.maximum(level-black, 0) / (r.white_level-black)


def normalize(a):
    """Return the standard analysis image, or a dark-frame flag and no stretch."""
    low, high = np.percentile(a[::4, ::4], [.3, 99.7])
    if high < .008 or high-low < .002:
        return None, high
    return np.clip((a-low)*255/(high-low), 0, 255).astype('uint8'), high


def enhance(a):
    return cv.createCLAHE(2.5, (24, 16)).apply(a)


def save(path, a):
    ok, data = cv.imencode(path.suffix, a)
    if not ok:
        raise IOError(path)
    path.write_bytes(data)


def prepare(archive, out):
    rows = []
    with zipfile.ZipFile(archive) as z:
        groups = {}
        for name in z.namelist():
            p = Path(name)
            ext = p.suffix.lower()
            if ext in ('.nef', '.jpg', '.jpeg'):
                groups.setdefault(p.stem, {})[ext] = name
        for stem, files in sorted(groups.items()):
            if not stem or stem in ('.','..') or ':' in stem:
                raise ValueError(stem)
            raw = '.nef' in files
            jpg = files.get('.jpg') or files.get('.jpeg')
            meta = {}
            if jpg:
                with Image.open(io.BytesIO(z.read(jpg))) as im:
                    meta = im.getexif().get_ifd(34665)
            a = decode(z.read(files['.nef'] if raw else jpg), raw)
            if not raw:
                a = cv.resize(a, None, fx=.5, fy=.5, interpolation=cv.INTER_AREA)/255
            b, high = normalize(a)
            status = 'dark' if b is None else 'ok'
            if status == 'ok':
                save(out/(stem+'.png'), b)
                save(out/(stem+'.jpg'), enhance(b))
            rows.append([stem, 'NEF' if raw else 'JPEG', status,
                         *[str(meta.get(k,'')) for k in (37386,33434,33437,34855)],
                         round(high,5),round(float((a>=.995).mean()),6)])
            print(*rows[-1], flush=True)
    with (out/'frames.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('id source status mm seconds aperture iso p997 near_white_cell_fraction'.split())
        writer.writerows(rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.archive, args.out)
