"""Cross-light, cross-scale screening of IR strokes."""
import argparse
import csv
from pathlib import Path
import warnings
import cv2 as cv
import numpy as np
from compare import read, save, strokes, enhance
from register import SIZE


def median(images):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        return np.nan_to_num(np.nanmedian(np.stack(images),axis=0)).astype('uint8')


def group(row):
    if float(row['mm'])>=80:
        return 'close'
    v=float(row['left_right'])
    return 'left' if v>.5 else 'right' if v<-.5 else 'front'


def clip(a):
    return np.clip(a,0,255).astype('uint8')


def gradient(a):
    return cv.GaussianBlur(cv.Canny(cv.GaussianBlur(a,(0,0),2),18,38),(0,0),4)


def phone(vis,ir,root):
    a,b=gradient(ir),gradient(cv.cvtColor(vis,cv.COLOR_BGR2GRAY))
    before=cv.computeECC(a,b)
    M=np.eye(2,3,dtype='f')
    try:
        _,M=cv.findTransformECC(a,b,M,cv.MOTION_AFFINE,(3,50,.0001))
    except cv.error:
        M=np.eye(2,3,dtype='f')
    corners=np.float32([[0,0],[0,SIZE[1]],[SIZE[0],0],SIZE])
    if np.linalg.norm(cv.transform(corners[None],M)[0]-corners,axis=1).max()>15:
        M=np.eye(2,3,dtype='f')
    flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP
    after=cv.computeECC(a,cv.warpAffine(b,M,SIZE,flags=flags))
    if after<=before:
        M=np.eye(2,3,dtype='f')
    print('RGB correlation',before,after,M,flush=True)
    np.savetxt(root/'rgb-transform.txt',M)
    return lambda img: cv.warpAffine(img,M,SIZE,flags=flags,borderMode=cv.BORDER_REFLECT)


def combine(root,out,net):
    if not (out/'crack.png').exists():
        raise ValueError('Run cracks.py first')
    with (out/'geometry.csv').open() as f:
        frames=[r for r in csv.DictReader(f) if r['status']=='ok']
    layers, neural, counts = {},{},{}
    for label in ['front','left','right','close']:
        imgs,edges,adjusted=[],[],[]
        for row in frames:
            if group(row)!=label:
                continue
            key=row['id']
            b=read(out/(key+'.png'))
            H=np.load(out/(key+'.npy'))
            e=read(net/(key+'-edge.png'))
            h,w=read(root/(key+'.png')).shape
            edge=cv.warpPerspective(e,H@np.diag([w/e.shape[1],h/e.shape[0],1]),SIZE)
            valid=cv.erode((b>0).astype('uint8'),np.ones((25,25),'uint8'))>0
            if label=='close':
                # Correct low-frequency gain in the common field only.
                mean=cv.blur(b.astype('f'),(55,55))
                aim=cv.blur(layers['front'].astype('f'),(55,55))
                adjusted.append(np.where(valid,b*(aim+10)/(mean+10),np.nan).clip(0,255))
            imgs.append(np.where(valid,b.astype('f'),np.nan))
            edges.append(np.where(valid,edge.astype('f'),np.nan))
        if not imgs:
            raise ValueError('No frames for '+label)
        counts[label]=np.sum(np.isfinite(imgs),axis=0)
        layers[label]=median(imgs)
        if adjusted:
            save(out/'unadjusted.png',layers[label])
            layers[label]=median(adjusted)
        neural[label]=median(edges)
        print(label,len(imgs),np.percentile(counts[label],[0,10,50,100]),flush=True)
        save(out/(label+'.png'),layers[label])
        save(out/(label+'-edges.png'),neural[label])
    save(out/'coverage.png',clip(counts['close']*255/counts['close'].max()))
    screen(root,out,net,layers,neural,counts)


def screen(root,out,net,layers,neural,counts):
    ir=layers['front']
    transform=phone(read(root/'visible.jpg',1),ir,out)
    vis=transform(read(root/'visible.jpg',1))
    save(out/'visible.jpg',vis)
    rgb=transform(read(net/'rgb-edge.png'))
    prediction=transform(read(out/'crack.png'))
    gray=cv.cvtColor(vis,cv.COLOR_BGR2GRAY)
    bright=cv.morphologyEx(gray,cv.MORPH_TOPHAT,cv.getStructuringElement(cv.MORPH_ELLIPSE,(19,19)))
    crack=np.maximum(prediction,clip((bright.astype('f')-30)*4))
    save(out/'damage.png',crack)
    # Symmetric high-pass comparison limits broad illumination gradients.
    def hp(a):
        return cv.GaussianBlur(a,(0,0),1.6).astype('f')-cv.blur(a,(29,29))
    relief=np.abs(hp(layers['left'])-hp(layers['right']))
    save(out/'relief.png',clip(relief*10))
    response={k:cv.dilate(strokes(v),np.ones((5,5),'uint8')) for k,v in layers.items()}
    both=np.minimum(response['left'],response['right'])
    common=np.minimum(response['front'],response['close'])
    edge=np.minimum(neural['front'],neural['close'])
    save(out/'persistent.png',edge)
    major=cv.dilate(np.maximum(rgb,crack),np.ones((15,15),'uint8'))
    strength=np.minimum(common,both).astype('f')*(.35+edge/80)/(1+relief/7)
    strength[(major>=100)|(counts['close']<3)]=0
    seams=cv.morphologyEx(counts['close'].astype('f'),cv.MORPH_GRADIENT,np.ones((49,49),'uint8'))
    strength[seams>0]=0
    strength[:45]=strength[-45:]=0
    strength[:,:45]=strength[:,-45:]=0
    save(out/'score.png',clip(strength*16))
    mask=cv.morphologyEx((strength>5).astype('uint8'),cv.MORPH_CLOSE,np.ones((5,5),'uint8'))
    _,labels,stats,_=cv.connectedComponentsWithStats(mask)
    result=[]
    for k,(x,y,w,h,area) in enumerate(stats[1:],1):
        if max(w,h)<25 or area<75:
            continue
        yy,xx=np.where(labels[y:y+h,x:x+w]==k)
        eigen=np.linalg.eigvalsh(np.cov([xx,yy]))
        if eigen[1]<6*eigen[0] or area>3500:
            continue
        pts=yy+y,xx+x
        rank=float(strength[pts].mean()*np.sqrt(max(w,h)))
        result.append([round(rank,2),x,y,w,h,int(counts['close'][pts].min()),
                       round(float(relief[pts].mean()),2),round(float(edge[pts].mean()),1)])
    result.sort(reverse=True)
    marks=cv.cvtColor(enhance(layers['close']),cv.COLOR_GRAY2BGR)
    with (out/'review.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('rank score x y w h min_views85 light_change edge'.split())
        for i,r in enumerate(result,1):
            writer.writerow([i,*r])
            if i<=12:
                x,y,w,h=r[1:5]
                cv.rectangle(marks,(x-5,y-5),(x+w+5,y+h+5),(0,210,255),3)
                cv.putText(marks,str(i),(x,y-10),0,1,(0,210,255),2)
    save(out/'marks.jpg',marks)
    save(out/'preview.jpg',cv.resize(marks,(970,762),interpolation=cv.INTER_AREA))
    html=Path(__file__).with_name('inspect.html').read_text(encoding='utf8')
    with (out/'geometry.csv').open() as f:
        names=[r['id'] for r in csv.DictReader(f) if r['status']=='ok' and group(r)=='close']
    listing=json.dumps(names,ensure_ascii=True).replace('<','\\u003c')
    html=html.replace('/*FRAMES*/[]',listing)
    (out/'index.html').write_text(html,encoding='utf8')
    print('Review',len(result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('root','out','net'):
        p.add_argument(arg,type=Path)
    combine(**vars(p.parse_args()))
