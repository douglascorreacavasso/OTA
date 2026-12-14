"""OTA V14: compare aligned metric depth from the same stationary camera."""
import cv2
import numpy as np
from .visao3d import rgb_check

UNKNOWN, STABLE, NEARER, FARTHER = 0, 1, 2, 3


def compare_depth(reference, current, *, fixed_camera, absolute_m=.08,
                  relative=.04, min_area=32, valid_mask=None):
    """Detect changed visible surfaces, not object identity or confirmed removal.

    Both arrays must use the same stationary, calibrated, rectified camera and
    optical Z in meters. Caller attests alignment; no implicit pose correction.
    """
    if fixed_camera is not True:
        raise ValueError('Stationary aligned camera required')
    if not np.isfinite([absolute_m,relative]).all() or absolute_m<=0 or relative<0 or not isinstance(min_area,int) or min_area<1:
        raise ValueError('Invalid change thresholds')
    a,b=np.asarray(reference,dtype=float),np.asarray(current,dtype=float)
    if a.ndim!=2 or a.shape!=b.shape or min(a.shape)<2:
        raise ValueError('Depth maps must have matching HxW shape')
    valid=np.isfinite(a)&np.isfinite(b)&(a>0)&(b>0)
    if valid_mask is not None:
        mask=np.asarray(valid_mask)
        if mask.shape!=a.shape or mask.dtype!=bool:
            raise ValueError('Expected aligned boolean validity mask')
        valid &= mask
    delta=np.zeros(a.shape,float)
    np.subtract(b,a,out=delta,where=valid)
    tolerance=np.maximum(absolute_m,relative*np.where(valid,np.minimum(a,b),0))
    labels=np.zeros(a.shape,np.uint8)
    labels[valid&(np.abs(delta)<=tolerance)]=STABLE
    regions=[]
    for kind,condition,name in [(NEARER,delta < -tolerance,'nearer_surface'),(FARTHER,delta > tolerance,'farther_surface')]:
        n,components,stats,_=cv2.connectedComponentsWithStats((valid&condition).astype(np.uint8),connectivity=8)
        for i in range(1,n):
            x,y,w,h,area=map(int,stats[i])
            if area<min_area: continue
            m=components==i; labels[m]=kind
            regions.append(dict(kind=name,bbox_px=[x,y,w,h],area_px=area,median_delta_m=float(np.median(delta[m]))))
    counts=np.bincount(labels.ravel(),minlength=4)
    return dict(labels=labels,regions=sorted(regions,key=lambda r:-r['area_px']),counts={k:int(v) for k,v in zip(('unknown','stable','nearer','farther'),counts)},comparable_fraction=float(valid.mean()))


def render(rgb,result):
    rgb_check(rgb)
    labels=result['labels']
    if labels.shape!=rgb.shape[:2]: raise ValueError('Image shape mismatch')
    out=rgb.copy()
    for kind,color in [(UNKNOWN,[90,90,90]),(NEARER,[255,100,30]),(FARTHER,[30,190,255])]:
        m=labels==kind; out[m]=(.55*rgb[m]+.45*np.array(color)).astype(np.uint8)
    return out
