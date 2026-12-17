"""Estimate appearance changes in aligned image pairs using robust photometric evidence."""
import math
import cv2
import numpy as np

def compare(reference, observed, *, min_support=.7, max_residual=.035, min_gain_change=.12):
    a,b=np.asarray(reference),np.asarray(observed)
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<16 or a.shape[0]*a.shape[1]>1920*1080:
        raise ValueError("Aligned RGB uint8 frames within 1080p required")
    if not all(math.isfinite(v) for v in (min_support,max_residual,min_gain_change)) or not .5<=min_support<=1 or not .005<=max_residual<=.15 or not .05<=min_gain_change<=.5:
        raise ValueError("Invalid thresholds")
    # Fit in linear-light RGB; restrict to unsaturated, non-dark pixels.
    def linear(x):
        x=x.astype(np.float32)/255.
        return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    x,y=linear(a),linear(b)
    valid=(a.min(2)>=20)&(a.max(2)<=235)&(b.min(2)>=10)&(b.max(2)<=245)
    if valid.sum()<64:
        return {"schema":"ota.illumination-events.v1","status":"insufficient_evidence","gain_rgb":None,"support_fraction":float(valid.mean()),
                "residual_median":None,"local_regions":[],"lighting_cause_verified":False}
    gains=np.median(y[valid]/np.maximum(x[valid],1e-6),axis=0)
    residual=np.max(np.abs(y-x*gains),axis=2)
    compatible=(residual<=max_residual)&valid
    support=float(compatible.sum()/valid.sum())
    shift=float(np.max(np.abs(gains-1)))
    status=("global_photometric_change_candidate" if support>=min_support and shift>=min_gain_change else
            "no_large_global_change_candidate" if support>=min_support else "mixed_change")
    # Report only coherent deviations, never call them shadows by default.
    m=((residual>max_residual)&valid).astype(np.uint8)
    n,_,stats,_=cv2.connectedComponentsWithStats(m,connectivity=8)
    regions=[{"box_xyxy":[int(u),int(v),int(u+w),int(v+h)],"pixels":int(area)} for u,v,w,h,area in stats[1:] if area>=16]
    regions.sort(key=lambda r:(-r["pixels"],r["box_xyxy"]))
    return {"schema":"ota.illumination-events.v1","status":status,"gain_rgb":gains.tolist(),"valid_fraction":float(valid.mean()),
            "support_fraction":support,"residual_median":float(np.median(residual[valid])),"local_regions":regions[:256],
            "regions_truncated":len(regions)>256,"lighting_cause_verified":False,"alignment_verified":False}
