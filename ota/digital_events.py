"""Offline, opt-in digital change observations. No screen capture or action inference."""
import math
import numpy as np
import cv2

def compare(reference, current, *, threshold=24, min_area=8):
    if type(threshold) is not int or not 1 <= threshold <= 255 or type(min_area) is not int or min_area < 1:
        raise ValueError("Invalid thresholds")
    a,b=np.asarray(reference),np.asarray(current)
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.shape!=b.shape or a.ndim!=3 or a.shape[2]!=3 or not a.size:
        raise ValueError("Aligned RGB uint8 frames required")
    if a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("Frame exceeds pixel budget")
    changed=np.max(cv2.absdiff(a,b),axis=2)>=threshold
    count,_,stats,_=cv2.connectedComponentsWithStats(changed.astype(np.uint8),connectivity=8)
    regions=[{"box_xyxy":[int(x),int(y),int(x+w),int(y+h)],"area_px":int(area)}
             for x,y,w,h,area in stats[1:] if area>=min_area]
    regions.sort(key=lambda r:(-r["area_px"],r["box_xyxy"]))
    return {"schema":"ota.digital-change.v1","size_px":[a.shape[1],a.shape[0]],
            "changed_fraction":float(changed.mean()),"regions":regions,
            "action":None,"status":"change_observed" if regions else "no_region_above_threshold"}

class DigitalEvents:
    """Adjacent-frame changes, bounded state, caller-provided strictly increasing seconds."""
    def __init__(self, *, threshold=24,min_area=8):
        self.threshold,self.min_area=threshold,min_area
        self._previous=None
        self._timestamp=None

    def update(self, frame, timestamp):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or (self._timestamp is not None and timestamp<=self._timestamp):
            raise ValueError("Timestamp must strictly increase")
        a=np.asarray(frame)
        if self._previous is None:
            result=compare(a,a,threshold=self.threshold,min_area=self.min_area)
            result["status"]="baseline"
        else:
            result=compare(self._previous,a,threshold=self.threshold,min_area=self.min_area)
        result.update(timestamp_s=float(timestamp),previous_timestamp_s=self._timestamp)
        self._previous=a.copy()
        self._timestamp=float(timestamp)
        return result
