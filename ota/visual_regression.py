"""Compare aligned rendered screenshots with OpenCV and scikit-image SSIM."""
import math
import cv2
import numpy as np
from skimage.metrics import structural_similarity

def compare(reference, candidate, *, pixel_threshold=20, min_area=16, max_regions=256, ignore_mask=None):
    a,b=np.asarray(reference),np.asarray(candidate)
    if a.shape!=b.shape or a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<7 or a.shape[0]*a.shape[1]>1920*1080:
        raise ValueError("Matching aligned RGB uint8 screenshots up to 1080p required")
    if any(type(x) is not int for x in (pixel_threshold,min_area,max_regions)) or not 1<=pixel_threshold<=255 or min_area<1 or not 1<=max_regions<=1024:
        raise ValueError("Invalid comparison limits")
    if ignore_mask is None: valid=np.ones(a.shape[:2],bool)
    else:
        mask=np.asarray(ignore_mask)
        if mask.shape!=a.shape[:2] or mask.dtype!=bool:raise ValueError("Boolean ignore mask required")
        valid=~mask
    if not valid.any():raise ValueError("No comparable pixels")
    # Exclude ignored pixels from both image comparison and SSIM neighborhoods.
    safe=b.copy();safe[~valid]=a[~valid]
    score,field=structural_similarity(a,safe,channel_axis=2,data_range=255,full=True,win_size=7)
    support=cv2.erode(valid.astype(np.uint8),np.ones((7,7),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
    ssim=float(field.mean(axis=2)[support].mean()) if support.any() else None
    delta=cv2.absdiff(a,b).max(axis=2)
    changed=(delta>=pixel_threshold)&valid
    n,_,stats,_=cv2.connectedComponentsWithStats(changed.astype(np.uint8),8)
    regions=[]
    for x,y,w,h,area in stats[1:]:
        if area>=min_area:regions.append({"box_xyxy":[int(x),int(y),int(x+w),int(y+h)],"changed_pixels":int(area)})
    regions.sort(key=lambda r:(-r["changed_pixels"],r["box_xyxy"]))
    return {"schema":"ota.visual-regression.v1","ssim_candidate":ssim,"changed_fraction":float(changed.sum()/valid.sum()),
            "compared_pixels":int(valid.sum()),"ignored_pixels":int((~valid).sum()),"regions":regions[:max_regions],
            "regions_truncated":len(regions)>max_regions,"alignment_verified":False,"defect_verified":False,"requires_review":True}
