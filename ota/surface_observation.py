"""OTA: explicit native-resolution material samples, no depth or material-ID claims."""
import cv2
import numpy as np
from .visao3d import rgb_check, subject_mask


def inspect_surface(rgb, roi, *, confirmed=False):
    rgb_check(rgb)
    if len(roi) != 4 or any(type(v) is not int for v in roi):
        raise ValueError('Expected integer x,y,w,h')
    x,y,w,h=roi
    H,W=rgb.shape[:2]
    if x<0 or y<0 or min(w,h)<16 or x+w>W or y+h>H or w*h>262144:
        raise ValueError('Invalid surface ROI or budget')
    if not confirmed:
        raise ValueError('Material-only ROI requires explicit review; object mask is not material segmentation')
    patch=np.ascontiguousarray(rgb[y:y+h,x:x+w].copy())
    gray=cv2.cvtColor(patch,cv2.COLOR_RGB2GRAY).astype(float)
    gx=cv2.Sobel(gray,cv2.CV_64F,1,0,ksize=3);gy=cv2.Sobel(gray,cv2.CV_64F,0,1,ksize=3)
    J=np.array([[np.mean(gx*gx),np.mean(gx*gy)],[np.mean(gx*gy),np.mean(gy*gy)]])
    val,vec=np.linalg.eigh(J);axis=vec[:,1]; strength=float((val[1]-val[0])/max(val.sum(),1e-12))
    return patch, {'roi':list(roi),'native_size':[w,h], 'rgb_quantiles':np.percentile(patch,[5,25,50,75,95],axis=(0,1)).tolist(),
                   'edge_orientation_deg':float(np.degrees(np.arctan2(axis[1],axis[0]))%180) if strength>.05 else None,
                   'orientation_strength':strength, 'gradient_xy':[float(np.abs(np.diff(gray,axis=i)).mean()) for i in (1,0)],
                   'mode':'reviewed_roi','physical_material':None,'metric_depth':None}
