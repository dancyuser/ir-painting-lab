"""Planar calibration in original OpenCV pixel coordinates, independent of display size."""
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np


def corners(points, shape=None):
    p = np.asarray(points, dtype=float).reshape(4, 2)
    edges = np.roll(p, -1, axis=0) - p
    lengths = np.linalg.norm(edges, axis=1)
    turns = np.linalg.det(np.stack([edges, np.roll(edges, -1, axis=0)], axis=1))
    if (not np.isfinite(p).all() or min(lengths) < 5 or
            np.any(turns < .05 * lengths * np.roll(lengths, -1))):
        raise ValueError('Нужны четыре разных угла по часовой стрелке без пересечений')
    if shape is not None and (np.any(p < 0) or np.any(p > np.array(shape[:2][::-1])-1)):
        raise ValueError('Углы за пределами фотографии')
    return p


def detect(image, size=None):
    from boundary import preview, rescale, single
    gray = preview(image)
    found = single(gray, size)
    return None if found is None else rescale(found[0],gray.shape,image.shape)


def propose(image):
    """Propose the largest supported quad. Hough fallback joins interrupted sides."""
    h, w = image.shape[:2]
    scale = min(1., 1400/max(w, h))
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv.resize(gray, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    y, x = gray.shape
    blur = cv.GaussianBlur(gray, (5, 5), 1.2)
    candidates = []
    for low in (12, 35, 70):
        edges = cv.Canny(blur, low, 2*low)
        joined = cv.morphologyEx(edges, cv.MORPH_CLOSE, np.ones((5, 5), 'uint8'))
        for c in cv.findContours(joined, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            if cv.contourArea(c) < .12*x*y:
                continue
            for fraction in (.012, .025, .045):
                q = cv.approxPolyDP(c, fraction*cv.arcLength(c, True), True)
                if len(q) == 4 and cv.isContourConvex(q):
                    q = q.reshape(4, 2)
                    if cv.contourArea(q, oriented=True) < 0:
                        q = q[::-1]
                    candidates.append(np.roll(q, -q.sum(axis=1).argmin(), axis=0))
                    break
        lines = cv.HoughLinesP(edges, 1, np.pi/720, max(20, min(x,y)//7),
                               minLineLength=.22*min(x,y), maxLineGap=.04*min(x,y))
        sides = [[], [], [], []]
        for a,b,c,d in ([] if lines is None else lines[:,0].astype(float)):
            if abs(d-b) < .35*abs(c-a):
                side = 0 if b+d < y else 2
                if .72*y < b+d < 1.28*y:
                    continue
            elif abs(c-a) < .35*abs(d-b):
                side = 3 if a+c < x else 1
                if .72*x < a+c < 1.28*x:
                    continue
            else:
                continue
            sides[side].append((np.hypot(c-a,d-b), [b-d,c-a,a*d-b*c]))
        if all(sides):
            lines = np.array([max(s)[1] for s in sides])
            q = np.cross(np.roll(lines, 1, axis=0), lines)
            candidates.append(q[:,:2]/q[:,2:])
    support = cv.dilate(cv.Canny(blur, 10, 20), np.ones((7,7), 'uint8'))
    best, score = None, 0
    for q in candidates:
        try:
            q = corners(q, gray.shape)
        except ValueError:
            continue
        samples = np.linspace(q, np.roll(q,-1,axis=0), 150).round().astype(int)
        votes = (support[samples[:,:,1], samples[:,:,0]] > 0).mean(axis=0)
        area = cv.contourArea(q.astype('f'))/(x*y)
        if area >= .12 and votes.min() >= .45 and area*votes.mean() > score:
            score = area*votes.mean()
            best = (q+.5)*[w/x,h/y]-.5
    return best


def transform(points, size):
    p = corners(points)
    w, h = size
    if not np.isfinite(size).all() or min(size) <= 0:
        raise ValueError('Введите положительные ширину и высоту в мм')
    # Solve in double precision for stable derivatives when editing large images.
    dest = np.array([[0,0],[w,0],[w,h],[0,h]], float)
    base = np.column_stack([p, np.ones(4)])
    rows = np.kron(base, np.eye(2))  # interleaved coefficients
    system = np.column_stack([rows, -dest.reshape(-1,1)*np.repeat(p,2,axis=0)])
    a = np.linalg.solve(system, dest.ravel())
    return np.array([a[:6:2], a[1:6:2], [*a[6:], 1.]])


def project(matrix, points):
    return cv.perspectiveTransform(np.asarray(points, float).reshape(1,-1,2), matrix)[0]


def measurement(points, size, segment, errors):
    """First-order propagation of independent standard uncertainties, in mm."""
    uw, uh, corner_px, end_px = errors
    if not np.isfinite(errors).all() or min(errors) < 0:
        raise ValueError('Неопределённости должны быть неотрицательными')
    values = np.r_[np.ravel(points), size, np.ravel(segment)].astype(float)
    sigma = np.repeat([corner_px, uw, uh, end_px], [8,1,1,4])

    def distance(v):
        matrix = transform(v[:8], v[8:10])
        a, b = project(matrix, v[10:])
        return np.linalg.norm(a-b)

    length = distance(values)
    if not np.isfinite(length) or length < 1e-8:
        raise ValueError('Выберите две разные точки')
    effects = []
    for delta in np.eye(14)*.001:
        effects.append((distance(values+delta)-distance(values-delta))/.002)
    contributions = np.array(effects)*sigma
    return float(length), float(np.linalg.norm(contributions))


def identity(image):
    return hashlib.sha256(np.ascontiguousarray(image)).hexdigest()


def uncertainty_grid(points, size, errors, n=9):
    """Position uncertainty at fixed image locations, including point selection."""
    uw,uh,uc,up = errors
    if not np.isfinite(errors).all() or min(errors)<0:
        raise ValueError('Неверная неопределённость')
    grid = np.stack(np.meshgrid(*[np.linspace(0,d,n) for d in size]),axis=-1)
    pixels = project(np.linalg.inv(transform(points,size)),grid)
    values = np.r_[np.ravel(points),size,0.,0.]
    sigmas = np.r_[np.full(8,uc),uw,uh,up,up]
    variance = np.zeros_like(pixels)

    def locations(v):
        return project(transform(v[:8],v[8:10]),pixels+v[10:])

    for delta,sigma in zip(np.eye(12)*.001,sigmas):
        variance += ((locations(values+delta)-locations(values-delta))*sigma/.002)**2
    return np.sqrt(variance.sum(axis=1)).reshape(n,n)


def load_profile(path, image):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if (data['version'] != 1 or data['shape'] != list(image.shape)
            or data['sha256'] != identity(image)):
        raise ValueError('Калибровка относится к другому кадру или версии')
    corners(data['corners'], image.shape)
    transform(data['corners'], data['size_mm'])
    return data
