"""Visual UI region candidates from an authorized RGB screenshot, not DOM semantics."""
import cv2
import numpy as np

def _iou(a,b):
    n=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return n/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-n)

def detect(frame, *, min_area=100, max_regions=256):
    a=np.asarray(frame)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("RGB uint8 screenshot required, within pixel budget")
    if type(min_area)!=int or min_area<1 or type(max_regions)!=int or not 1<=max_regions<=1024:
        raise ValueError("Invalid candidate limits")
    h,w=a.shape[:2]
    # Per-channel edges retain isoluminant colored boundaries.
    edges=np.maximum.reduce([cv2.Canny(a[:,:,i],40,100) for i in range(3)])
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in contours:
        x,y,bw,bh=cv2.boundingRect(c)
        area=bw*bh
        if min(bw,bh)<8 or area<min_area or area>=.95*w*h:
            continue
        fill=cv2.contourArea(c)/area
        poly=cv2.approxPolyDP(c,.025*cv2.arcLength(c,True),True)
        if fill<.68 or len(poly)!=4 or not cv2.isContourConvex(poly):
            continue
        candidates.append({"box_xyxy":[x,y,x+bw,y+bh],"rectangularity":float(fill),"kind":"rectangular_region_candidate","semantic_role":None})
    candidates.sort(key=lambda r:(-r["rectangularity"],r["box_xyxy"]))
    kept=[]
    for r in candidates:
        if not any(_iou(r["box_xyxy"],k["box_xyxy"])>.75 for k in kept):
            kept.append(r)
            if len(kept)==max_regions: break
    kept.sort(key=lambda r:(r["box_xyxy"][1],r["box_xyxy"][0]))
    return {"schema":"ota.ui-regions.v1","size_px":[w,h],"regions":kept,
            "limit_reached":len(kept)==max_regions,"semantic_roles_verified":False}
