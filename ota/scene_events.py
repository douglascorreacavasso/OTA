"""Detect candidate abrupt visual transitions in chronological RGB samples."""
import math
import cv2
import numpy as np

def _features(frame):
    a=np.asarray(frame)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("RGB uint8 frame within pixel budget required")
    h,w=a.shape[:2]; scale=min(1.,256/max(h,w))
    small=cv2.resize(a,(max(1,round(w*scale)),max(1,round(h*scale))),interpolation=cv2.INTER_AREA)
    # Joint RGB histogram captures color distribution, independent of location.
    hist=cv2.calcHist([small],[0,1,2],None,[8,8,8],[0,256]*3).ravel()
    hist/=hist.sum()
    return small,hist,(h,w)

def detect(samples, *, pixel_threshold=.22, histogram_threshold=.35, max_frames=1800):
    if not all(math.isfinite(v) and 0<v<=1 for v in (pixel_threshold,histogram_threshold)) or type(max_frames) is not int or not 1<=max_frames<=10000:
        raise ValueError("Invalid transition thresholds or budget")
    previous=None; last=None; count=0; events=[]; truncated=False
    for t,frame in samples:
        if count>=max_frames: truncated=True;break
        if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or (last is not None and t<=last):
            raise ValueError("Strictly increasing finite seconds required")
        small,hist,shape=_features(frame)
        if previous is not None:
            a,b,old_shape=previous
            if shape!=old_shape: raise ValueError("Frame geometry changed")
            pixel=float(cv2.absdiff(a,small).mean()/255.)
            color=float(np.abs(b-hist).sum()/2)
            if pixel>=pixel_threshold:
                kind="abrupt_transition_candidate" if color>=histogram_threshold else "spatial_change_candidate"
                events.append({"kind":kind,"interval_s":[float(last),float(t)],"sample_index":count,
                               "pixel_difference":pixel,"histogram_distance":color,"requires_review":True})
        previous=(small,hist,shape);last=t;count+=1
    return {"schema":"ota.scene-events.v1","processed_samples":count,"events":events,"truncated":truncated,
            "semantic_scene_verified":False,"cut_timestamp_verified":False}
