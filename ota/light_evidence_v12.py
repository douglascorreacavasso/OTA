import cv2
import numpy as np

def estimate_light(rgb,mask,normal,exclude=None):
    # Lambertian candidate fit on smooth observed luminance, not unique inverse lighting.
    mask=np.asarray(mask,bool); rgb=np.asarray(rgb,np.float32)/255
    if exclude is not None:mask=mask&~np.asarray(exclude,bool)
    if mask.sum()<64:return {'status':'insufficient','direction':None,'score':None,'margin':None}
    lum=(rgb**2.2)@np.array([.2126,.7152,.0722],np.float32)
    valid=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))>0
    if valid.sum()<64:return {'status':'insufficient','direction':None,'score':None,'margin':None}
    def blur(v):return cv2.GaussianBlur(v*mask,(0,0),3)/np.maximum(cv2.GaussianBlur(mask.astype(np.float32),(0,0),3),1e-6)
    y=blur(lum)[valid]; scores=[]
    if y.std()<.005:return {'status':'ambiguous','direction':None,'score':None,'margin':None}
    for angle in range(0,360,45):
        a=np.deg2rad(angle); L=np.array([.7*np.cos(a),.7*np.sin(a),.75]);L/=np.linalg.norm(L)
        x=blur(np.maximum(0,normal@L))[valid]
        score=float(np.corrcoef(x,y)[0,1]) if x.std()>1e-6 else -1.
        scores.append((score,L.tolist()))
    scores.sort(reverse=True);best,L=scores[0];margin=best-scores[1][0]
    return {'status':'candidate' if best>.45 and margin>.08 else 'ambiguous','direction':L if best>.45 and margin>.08 else None,'score':best,'margin':margin}

def contact_shadow(mask,direction,strength=.20):
    # Deliberately limited illustrative contact shadow, not inferred scene geometry.
    h,w=mask.shape; dx=-float(direction[0])*min(h,w)*.025;dy=float(direction[1])*min(h,w)*.025
    shifted=cv2.warpAffine(mask.astype(np.float32),np.array([[1,0,dx],[0,1,dy]],np.float32),(w,h))
    return cv2.GaussianBlur(shifted,(0,0),max(1,min(h,w)*.012))*~mask*strength
