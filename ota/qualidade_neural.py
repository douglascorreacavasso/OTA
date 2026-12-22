"""Experimental OTA reliability advisory. Never overrides metric quality gates."""
from pathlib import Path
import json
import cv2
import numpy as np

WEIGHTS=Path(__file__).with_name('qualidade_neural_v1.json')
SCHEMA='ota.depth-quality-mlp/1'
FEATURES=('texture_5','highlight','residual_3','residual_5','spread_5','spread_11','depth','sobel_rgb')

def features(rgb, depth):
    z=np.asarray(depth,dtype=np.float32)
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)/255.
    valid=np.isfinite(z)&(z>0)
    filled=np.where(valid,z,0).astype(np.float32)
    norm=np.maximum(filled,.05)
    mean=cv2.blur(g,(5,5))
    tex=np.sqrt(np.maximum(cv2.blur(g*g,(5,5))-mean*mean,0))
    def spread(k):
        kernel=np.ones((k,k),np.uint8)
        lo=cv2.erode(np.where(valid,filled,np.float32(1e20)),kernel)
        hi=cv2.dilate(filled,kernel)
        return np.clip((hi-lo)/norm,0,1)
    return np.stack([tex,(g>.90).astype(np.float32),
                     np.clip(np.abs(filled-cv2.medianBlur(filled,3))/norm,0,1),
                     np.clip(np.abs(filled-cv2.medianBlur(filled,5))/norm,0,1),
                     spread(5),spread(11),np.clip(filled/6.,0,4),
                     np.clip(np.abs(cv2.Sobel(g,-1,1,0)) + np.abs(cv2.Sobel(g,-1,0,1)),0,1)],axis=2)

def load_model(path=WEIGHTS):
    d=json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(d,dict) or d.get('schema')!=SCHEMA or d.get('features')!=list(FEATURES):raise ValueError('Incompatible model')
    shapes={'mean':(8,),'std':(8,),'w1':(8,12),'b1':(12,),'w2':(12,),'b2':()}
    for k,s in shapes.items():
        a=np.asarray(d[k],np.float32)
        if a.shape!=s or not np.isfinite(a).all():raise ValueError('Invalid weight')
        d[k]=a
    d['threshold']=float(d['threshold'])
    if not np.all(d['std']>0) or not 0<d['threshold']<=1:raise ValueError('Invalid normalization or threshold')
    return d

def score(x,d):
    x=np.clip((x-d['mean'])/d['std'],-12,12)
    z=np.maximum(0,x@d['w1']+d['b1'])@d['w2']+d['b2']
    return 1/(1+np.exp(-np.clip(z,-35,35)))

def advise(rgb, depth, usable, *, model_path=WEIGHTS):
    """Only marks suspicion within native-usable observations. Scores uncalibrated."""
    empty=np.zeros(np.shape(depth),bool)
    try:model=load_model(model_path)
    except (OSError,KeyError,ValueError,TypeError):
        return {'status':'fallback_model_unavailable','suspect':empty,'count':0,'threshold':None}
    mask=np.asarray(usable)
    depth=np.asarray(depth)
    if mask.dtype!=np.bool_ or mask.shape!=depth.shape or depth.shape!=rgb.shape[:2]:
        raise ValueError('Require a boolean native usable mask and aligned RGB-D')
    mask=mask & np.isfinite(depth) & (depth>0)
    out=empty.copy()
    out[mask]=score(features(rgb,depth)[mask],model)>=model['threshold']
    return {'status':'experimental_synthetic','suspect':out,'count':int(out.sum()),'threshold':model['threshold']}
