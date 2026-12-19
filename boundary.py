"""Conservative quadrilateral proposals and image-only registration of a painting."""
from dataclasses import dataclass
import cv2 as cv
import numpy as np
from calibration import corners, project, propose


def preview(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    f = min(1., 1400/max(gray.shape))
    return cv.resize(gray, None, fx=f, fy=f, interpolation=cv.INTER_AREA)


def rescale(p, source, target):
    return (p+.5)*np.array(target[:2][::-1])/source[:2][::-1]-.5


def geometry(q, size):
    edges = np.roll(q,-1,axis=0)-q
    length = np.linalg.norm(edges, axis=1)
    unit = edges/length[:,None]
    skew = abs((unit*np.roll(unit,1,axis=0)).sum(axis=1)).max()
    parallel = np.linalg.norm(unit[:2]+unit[2:],axis=1).max()
    aspect = (length[0]+length[2])/(length[1]+length[3])
    mismatch = 0 if size is None else abs(abs(np.log(aspect))-abs(np.log(size[0]/size[1])))
    return max(skew/.32, parallel/.24, mismatch/.115)


def refine(gray, q):
    """Follow local gradient ridges. Fit quadratic offsets to allow bowed edges."""
    lines, support, residual = [], [], []
    for a,b in zip(q,np.roll(q,-1,axis=0)):
        d = b-a
        normal = np.array([-d[1],d[0]])/np.linalg.norm(d)
        t = np.linspace(.025,.975,151)
        grid = a+t[:,None,None]*d+np.arange(-12,13)[None,:,None]*normal
        strip = cv.remap(gray,grid.astype('f'),None,cv.INTER_LINEAR,borderMode=cv.BORDER_REPLICATE)
        gradient = abs(np.diff(cv.GaussianBlur(strip.astype('f'),(5,1),.95),axis=1))
        offsets = np.arange(-11.5,12)
        peak = (gradient*np.exp(-abs(offsets)/14)).argmax(axis=1)
        z = offsets[peak]
        valid = gradient[np.arange(len(t)),peak] >= 3
        fit = np.zeros(3)
        mask = valid.copy()
        for radius in (7,4,2.5):
            if mask.sum()<25:
                break
            fit = np.polyfit(t[mask],z[mask],2)
            mask = valid & (abs(z-np.polyval(fit,t))<radius)
        support.append(mask.mean())
        residual.append(np.std((z-np.polyval(fit,t))[mask]) if mask.any() else 10.)
        delta = np.polyval(fit,[0.,1.])
        if mask.mean()<.58 or abs(delta).max()>9 or not mask[:35].any() or not mask[-35:].any():
            delta[:] = 0
        ends = np.array([a,b])+delta[:,None]*normal
        lines.append(np.cross(*np.column_stack([ends,[1,1]])))
    cross = np.cross(np.roll(lines,1,axis=0),lines)
    return cross[:,:2]/cross[:,2:], np.array(support), float(np.mean(residual))


def single(gray, size=None):
    h,w = gray.shape
    lo,hi = np.percentile(gray[::5,::5],[1,99])
    if hi-lo<8:
        return None
    stretch = np.clip((gray.astype(float)-lo)*230/(hi-lo),0,255).astype('uint8')
    best = None
    for src in (gray,stretch):
        p = propose(src)
        if p is None or geometry(p,size)>1.25:
            continue
        q,s,r = refine(stretch,p)
        # Limit the pull of shadows and inner paint ridges on a coherent outline.
        q = p + .2*(q-p)
        try:
            corners(q,gray.shape)
        except ValueError:
            continue
        g = geometry(q,size)
        if g>1 or s.min()<.30 or s.mean()<.57 or np.minimum(q,[w-1,h-1]-q).min()<2:
            continue
        score = float(.55*s.mean()+.3*s.min()+.15*(1-g))
        if best is None or score>best[1]+.13:
            best = (q,score,max(1.,r+4*(1-s.min())))
    return best


@dataclass
class Frame:
    name: str
    shape: tuple
    gray: np.ndarray
    local: tuple | None
    xy: np.ndarray
    desc: np.ndarray

    @classmethod
    def build(cls,name,shape,gray,size):
        local = single(gray,size)
        enhanced = cv.createCLAHE(2.5,(16,16)).apply(gray)
        keys,desc = cv.SIFT_create(3500,contrastThreshold=.013).detectAndCompute(enhanced,None)
        if desc is not None:
            desc = np.sqrt(desc/(desc.sum(axis=1,keepdims=True)+1.e-8))
        return cls(name,shape,gray,local,np.float32([k.pt for k in keys]),desc)


def match(src,dst):
    if min(len(src.xy),len(dst.xy))<20:
        return None
    matcher = cv.FlannBasedMatcher(dict(algorithm=1,trees=4),dict(checks=72))
    pairs = [(m.queryIdx,m.trainIdx) for m,n in matcher.knnMatch(src.desc,dst.desc,k=2)
             if m.distance < .79*n.distance]
    if len(pairs)<18:
        return None
    i,j = np.array(pairs).T
    H,mask = cv.findHomography(src.xy[i],dst.xy[j],cv.USAC_MAGSAC,3.,maxIters=6000)
    if H is None or mask.sum()<18 or mask.mean()<.08:
        return None
    x,y = src.xy[i[mask.ravel()>0]],dst.xy[j[mask.ravel()>0]]
    if min(cv.contourArea(cv.convexHull(points))/f.gray.size
           for points,f in [(x,src),(y,dst)])<.085:
        return None
    err = np.linalg.norm(project(H,x)-y,axis=1)
    if np.median(err)>1.6:
        return None
    return H,len(x),float(np.percentile(err,90))
