"""OTA V10: depth reliability cues, not glass or mirror recognition."""
import cv2
import numpy as np
from .visao3d import rgb_check

INVALID, LOW_TEXTURE, EDGE, HIGHLIGHT, DISAGREE = 1, 2, 4, 8, 16


def assess(rgb, depth, *, alternate=None, texture_min=4., edge_ratio=.08, agreement=.05):
    """Metric Z maps aligned to RGB. Alternate must be independently supplied.

    Flags may overlap. Conservative depth excludes invalid, discontinuity and
    alternate disagreement; appearance flags alone do not invalidate depth.
    """
    rgb_check(rgb)
    if not np.isfinite([texture_min,edge_ratio,agreement]).all() or min(texture_min,edge_ratio,agreement)<=0:
        raise ValueError('Invalid quality thresholds')
    z=np.asarray(depth,dtype=np.float32)
    if z.shape!=rgb.shape[:2]: raise ValueError('Depth shape mismatch')
    valid=np.isfinite(z)&(z>0)
    flags=np.zeros(z.shape,np.uint8); flags[~valid]|=INVALID
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean=cv2.blur(gray,(5,5)); var=cv2.blur(gray*gray,(5,5))-mean*mean
    flags[np.sqrt(np.maximum(var,0))<texture_min]|=LOW_TEXTURE
    flags[(rgb.max(axis=2)>=250)&(rgb.min(axis=2)>=200)]|=HIGHLIGHT
    lo=cv2.erode(np.where(valid,z,np.finfo(np.float32).max),(np.ones((3,3),np.uint8)))
    hi=cv2.dilate(np.where(valid,z,0),np.ones((3,3),np.uint8))
    edge=valid & ((hi-lo)>edge_ratio*np.where(valid,z,1))
    flags[edge]|=EDGE
    if alternate is not None:
        other=np.asarray(alternate,dtype=np.float32)
        if other.shape!=z.shape: raise ValueError('Alternate depth shape mismatch')
        ok=np.isfinite(other)&(other>0)
        mismatch=valid&(~ok | (np.abs(np.where(ok,other,0)-np.where(valid,z,0))>agreement*np.where(valid,z,1)))
        flags[mismatch]|=DISAGREE
    trusted=valid & ((flags&(EDGE|DISAGREE))==0)
    clean=np.where(trusted,z,np.nan)
    counts={name:int(np.count_nonzero(flags&bit)) for name,bit in [('invalid',INVALID),('low_texture',LOW_TEXTURE),('depth_edge',EDGE),('highlight',HIGHLIGHT),('disagreement',DISAGREE)]}
    return dict(flags=flags,depth=clean,usable=trusted,counts=counts,valid_fraction=float(valid.mean()),usable_fraction=float(trusted.mean()))


def render(rgb,result):
    """Red = rejected; amber = appearance warning only; green tint = usable."""
    rgb_check(rgb); out=rgb.copy(); flags=result['flags']; usable=result['usable']
    for mask,color in [(usable,np.array([30,200,110])),(usable&((flags&(LOW_TEXTURE|HIGHLIGHT))!=0),np.array([255,185,30])),(~usable,np.array([235,40,45]))]:
        out[mask]=(.55*rgb[mask]+.45*color).astype(np.uint8)
    return out
