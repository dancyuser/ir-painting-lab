"""Blind directional valley proposals for varying size linear mosaic crops."""
import cv2 as cv
import numpy as np

import profiles
from scale_search import SCALES
from ir_audit import neighbors


def detect(image, valid):
    """Return x1,y1,x2,y2,radius,log-depth. No original stroke positions used.

    Use faint's two consecutive bright-flank tests at scale_search scales.
    Search all 24 orientations per crop. Suppress nearby candidates within
    each scale to avoid losing thin valleys near broader, deeper ones.
    """
    image = np.asarray(image, np.float32)
    valid = np.asarray(valid, bool)
    if image.ndim != 2 or image.shape != valid.shape:
        raise ValueError('Expected matching two-dimensional arrays')
    h, w = image.shape
    if min(h, w) < 65:
        return np.empty((0, 6))
    valid = valid & np.isfinite(image) & (image > 0)
    src = np.log(np.maximum(1, np.where(valid, image, 1)))
    pools = [[] for _ in SCALES]
    center = np.array([w//2, h//2], float)
    for deg in np.arange(0.,180.,7.5):
        M = cv.getRotationMatrix2D(tuple(center),deg,1.)
        size = np.ceil(np.abs(M[:,:2]) @ [w,h] / 2).astype(int)
        M[:,2] += size-center
        patch = cv.warpAffine(src,M,tuple(2*size))
        for pool,(r,k) in zip(pools,SCALES):
            avg = cv.blur(patch,(24,k))
            valley = np.minimum(avg[:-2*r],avg[2*r:])-avg[r:-r]
            score = np.minimum(valley[:,:-24],valley[:,24:])
            peaks = cv.dilate(score, np.ones((21,21),'uint8'))
            iy,ix = np.where((score >= .012) & (score == peaks))
            if not len(ix):
                continue
            xy = np.stack([ix+12,iy+r],axis=1)
            xy = np.rint((xy-size)@M[:,:2]+center).astype(int)
            keep = ((xy>=32)&(xy<[w-32,h-32])).all(axis=1)
            if np.any(keep):
                pool.append(np.column_stack((xy[keep],np.full(keep.sum(),deg),score[iy[keep],ix[keep]])))
    selected = []
    mask = np.uint8(valid)
    for pool,(r,_) in zip(pools,SCALES):
        if not pool:
            continue
        points = np.concatenate(pool)
        used = np.zeros_like(mask)
        for i in np.argsort(-points[:,3],kind='stable'):
            px,py,deg,depth = points[i]
            x,y = int(px),int(py)
            if used[y,x] or not valid[y,x]:
                continue
            vec = 24*np.array([np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))])
            line = np.concatenate(([x,y]-vec,[x,y]+vec))
            pts = profiles.samples(line[None],np.array([r]))
            if not profiles.extract(mask,pts).all():
                continue
            cv.circle(used,(x,y),40,1,-1)
            selected.append((*line,r,depth))
    return np.array(sorted(selected,key=lambda row:-row[5])).reshape(-1,6)


def matching(proposals,line):
    """Return nearby proposals in score order, with the historical audit limits."""
    line = np.asarray(line,float)[:4]
    center = .5*(line[:2]+line[2:])
    proposals = np.asarray(proposals,float).reshape(-1,6)
    mids = .5*(proposals[:,:2]+proposals[:,2:4])
    near = proposals[np.linalg.norm(mids-center,axis=1)<=24]
    hits = [row for row in near if neighbors(line,row[:4],15,7,24)]
    return np.array(sorted(hits,key=lambda row:-row[5])).reshape(-1,6)


def detect_full(image, valid):
    """Scan 256-pixel ownership cells with 64 pixels of context on each side."""
    if image.shape != valid.shape or image.ndim != 2:
        raise ValueError('Expected matching two-dimensional arrays')
    h, w = image.shape
    results = []
    for y in range(0, h, 256):
        for x in range(0, w, 256):
            patch = np.zeros((384, 384), np.float32)
            mask = np.zeros((384, 384), bool)
            top, left = max(y-64, 0), max(x-64, 0)
            source = np.s_[top:y+320, left:x+320]
            tile = image[source]
            oy, ox = top-y+64, left-x+64
            dest = np.s_[oy:oy+tile.shape[0], ox:ox+tile.shape[1]]
            patch[dest], mask[dest] = tile, valid[source]
            candidates = detect(patch, mask)
            mid = (candidates[:, :2] + candidates[:, 2:4])/2
            owned = candidates[((mid >= 64) & (mid < 320)).all(axis=1)]
            owned[:, :4] += np.tile([x-64, y-64], 2)
            results.append(owned)
    return np.vstack(results) if results else np.empty((0, 6))
