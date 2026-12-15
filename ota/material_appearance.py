"""OTA material appearance inspection: ROI segmentation and multiscale texture evidence.
No claim of intrinsic albedo, physical depth or BRDF from one image."""
import cv2
import numpy as np
from .visao3d import rgb_check, subject_mask

def inspect(rgb, roi, *, sphere=False):
    rgb_check(rgb)
    x,y,w,h=map(int,roi)
    mask=subject_mask(rgb,roi)
    if sphere:
        yy,xx=np.indices(mask.shape)
        disk=((xx-(x+w/2))/(w*.43))**2+((yy-(y+h/2))/(h*.43))**2<=1
        mask &= disk
    mask=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    if mask.sum()<64: raise ValueError('Insufficient foreground')
    g=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY).astype(np.float32)
    low=cv2.GaussianBlur(g,(0,0),5)
    residual=g-low
    gx=cv2.Sobel(g,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(g,cv2.CV_32F,0,1,ksize=3)
    mag=np.hypot(gx,gy)
    angle=np.mod(np.arctan2(gy,gx),np.pi)
    hist=np.histogram(angle[mask],bins=8,range=(0,np.pi),weights=mag[mask])[0]
    hist=hist/max(float(hist.sum()),1e-8)
    bands=[float(np.std((cv2.GaussianBlur(g,(0,0),a)-cv2.GaussianBlur(g,(0,0),b))[mask])) for a,b in [(0.5,1.5),(1.5,3),(3,6)]]
    return {'pixels':int(mask.sum()),'median_rgb':np.median(rgb[mask],axis=0).tolist(),'rgb_p10':np.percentile(rgb[mask],10,axis=0).tolist(),'rgb_p90':np.percentile(rgb[mask],90,axis=0).tolist(),'detail_bands':bands,'gradient_histogram':hist.tolist(),'edge_p90':float(np.percentile(mag[mask],90)),'residual_std':float(np.std(residual[mask])),'scope':'visible appearance; lighting and reflectance unresolved'},mask

def compare(a,b):
    bands=np.asarray(a['detail_bands']); other=np.asarray(b['detail_bands'])
    return {'color_mae':float(np.mean(np.abs(np.asarray(a['median_rgb'])-b['median_rgb']))),'band_relative_error':float(np.mean(np.abs(bands-other)/np.maximum(bands,1.0))),'orientation_l1':float(np.abs(np.asarray(a['gradient_histogram'])-b['gradient_histogram']).sum()),'edge_relative_error':float(abs(a['edge_p90']-b['edge_p90'])/max(a['edge_p90'],1.0))}
