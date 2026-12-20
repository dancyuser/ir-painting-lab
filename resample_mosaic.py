"""Rebuild independent regions of a calibrated linear mosaic from resampled NEFs.

Registration, exposure times, focus grids, feathering and photometric gains are
fixed. Recompute HDR and blend, including exposure validity, for each draw.
The original global-only fallback is deliberately excluded from detail search.
"""
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from compare import read
from mosaic import feather


def plans(groups, tiles, n=64, seed=1701):
    """Stratify bootstrap draws by bracket, keeping exposure multiplicities."""
    rng = np.random.default_rng(seed)
    full = {name: 1 for ids in groups.values() for name in ids}
    result = {'base': full}
    for i in range(n):
        draw = {}
        for ids in groups.values():
            counts = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)))
            draw.update(zip(ids, map(int, counts)))
        result[f'boot_{i:03d}'] = draw
    for group, ids in groups.items():
        result['drop_'+group] = dict(full, **dict.fromkeys(ids, 0))
        if group in tiles:
            for name in ids:
                result['omit_'+name] = dict(full, **{name: 0})
    return result


def crop_grid(grid, x, y, w, h, size):
    """Bilinear resize on a subwindow with OpenCV's half-pixel convention."""
    xx = np.clip((np.arange(x,x+w)+.5)*grid.shape[1]/size[0]-.5, 0, grid.shape[1]-1)
    yy = np.clip((np.arange(y,y+h)+.5)*grid.shape[0]/size[1]-.5, 0, grid.shape[0]-1)
    ix, iy = xx.astype(int), yy.astype(int)
    dx, dy = np.float32(xx-ix), np.float32(yy-iy)[:,None]
    tmp = grid[:,ix]*(1-dx) + grid[:,np.minimum(ix+1,grid.shape[1]-1)]*dx
    return tmp[iy]*(1-dy) + tmp[np.minimum(iy+1,grid.shape[0]-1)]*dy


def _warp(raw, bad, H, size):
    a = cv.warpPerspective(raw,H,size)
    valid = cv.warpPerspective(bad,H,size,flags=cv.INTER_NEAREST,borderValue=2)==0
    return a, valid


class Bank:
    def __init__(self, root, boxes):
        self.root = Path(root)
        self.boxes = list(boxes)
        self.groups = {}
        self.seconds = {}
        with (self.root/'quality.csv').open() as f:
            for row in csv.DictReader(f):
                self.groups.setdefault(row['group'], []).append(row['id'])
                self.seconds[row['id']] = float(row['seconds'])
        with (self.root/'tiles.csv').open() as f:
            self.tiles = {r['group']: float(r['gain']) for r in csv.DictReader(f)}
        shape = np.load(self.root/'mosaic.npy',mmap_mode='r').shape
        self.size = shape[::-1]
        for x,y,w,h in self.boxes:
            if min(x,y)<0 or min(w,h)<=0 or x+w>shape[1] or y+h>shape[0]:
                raise ValueError('Invalid box')
        self.data = [{} for _ in self.boxes]
        self.sources = {}
        focus = {name:np.load(self.root/'focus'/(name+'.npy'))
                 for group in self.tiles for name in self.groups[group]}
        scores = {k:np.maximum.reduce([focus[j] for j in self.groups[k]]) for k in self.tiles}
        best = np.maximum.reduce(list(scores.values()))
        for group in self.tiles:
            M = np.loadtxt(self.root/(group+'-align.txt'))
            valid = read(self.root/(group+'-count.png'))
            valid = cv.warpAffine(valid,M,self.size,flags=cv.INTER_NEAREST|cv.WARP_INVERSE_MAP)
            taper = feather(valid>0)
            ratio = np.divide(scores[group],best,out=np.ones_like(best),where=best>0)
            ratio[scores[group]==0] = 1
            blend = np.clip(ratio**4,.04,1)
            for i,(x,y,w,h) in enumerate(self.boxes):
                A = M.copy()
                A[:,2] += M[:,:2]@[x,y]
                corners = np.float64([[0,0],[w-1,0],[0,h-1],[w-1,h-1]]) @ A[:,:2].T + A[:,2]
                left,top = np.floor(corners.min(0)).astype(int)-2
                width,height = np.ceil(corners.max(0)).astype(int)+3-[left,top]
                A[:,2] -= [left,top]
                weight = crop_grid(blend,x,y,w,h,self.size)*taper[y:y+h,x:x+w]
                self.data[i][group] = (A,weight,(left,top,width,height),{})
            del valid,taper
            for name in self.groups[group]:
                H = np.diag([2.75,2.75,1])@np.load(self.root/'geo'/(name+'.npy'))
                H = H@np.array([[.5,0,-.25],[0,.5,-.25],[0,0,1]])
                raw = np.load(self.root/'raw'/(name+'.npy'),mmap_mode='r')
                bad = cv.dilate(np.uint8(raw==65535),np.ones((3,3),'uint8'))
                self.sources[name] = raw,bad
                ratio = np.divide(focus[name],scores[group],out=np.ones_like(best),where=scores[group]>0)
                grid = np.clip(ratio**4,.04,1)
                for data in self.data:
                    A,weight,(x,y,w,h),frames = data[group]
                    if not weight.any():
                        continue
                    local = np.array([[1,0,-x],[0,1,-y],[0,0,1]])@H
                    signal,valid = _warp(raw,bad,local,(w,h))
                    frames[name] = local,signal,valid,crop_grid(grid,x,y,w,h,self.size)

    def plans(self,n=64,seed=1701):
        return plans(self.groups,self.tiles,n,seed)

    def render(self,index,plan,shifts=None):
        """Return radiance and number of distinct valid NEFs, not bootstrap votes.

        Shifts are inverse sampling translations or homographies in final mosaic pixels. Warp
        the native data directly rather than blurring with another interpolation.
        """
        x,y,w,h = self.boxes[index]
        total = np.zeros((h,w),'f')
        den = np.zeros_like(total)
        coverage = np.zeros((h,w),'uint8')
        for group,(A,weight,(left,top,width,height),frames) in self.data[index].items():
            if not frames or not any(plan.get(k,0) for k in frames):
                continue
            num = np.zeros((height,width),'f')
            exposure = np.zeros_like(num)
            count = np.zeros((height,width),'uint8')
            for name,(H,signal,valid,trust) in frames.items():
                m = plan.get(name,0)
                if m<=0:
                    continue
                if shifts is not None and name in shifts:
                    shift = np.asarray(shifts[name])
                    if shift.shape == (3,3):
                        # B maps global mosaic coordinates to the local HDR tile.
                        B = np.vstack([A,[0,0,1]])
                        B[:2,2] -= A[:,:2]@[x,y]
                        T = B@np.linalg.inv(shift)@np.linalg.inv(B)@H
                    else:
                        dx,dy = A[:,:2]@shift
                        T = np.array([[1,0,-dx],[0,1,-dy],[0,0,1]])@H
                    signal,valid = _warp(*self.sources[name],T,(width,height))
                contribution = trust*valid*m
                num += signal*contribution
                exposure += self.seconds[name]*contribution
                count += valid
            tile = np.divide(num,exposure,out=np.zeros_like(num),where=exposure>0)/8
            a = cv.warpAffine(tile,A,(w,h),flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP)
            seen = cv.warpAffine(count,A,(w,h),flags=cv.INTER_NEAREST|cv.WARP_INVERSE_MAP)
            usable = weight*(seen>0)
            total += a*usable*self.tiles[group]
            den += usable
            coverage += seen*(weight>0)
        return np.divide(total,den,out=np.zeros_like(total),where=den>0),coverage
