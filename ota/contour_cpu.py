"""Restricted optional adapter for authored synthetic shape images, no metric depth."""
import numpy as np
from .motriz_contour import motor

def analyze_cpu(rgb, roi):
    H,W=rgb.shape[:2]
    if len(roi)!=4 or any(type(v) is not int for v in roi):
        raise ValueError('Integral ROI')
    x,y,w,h=roi
    if min(w,h)<2 or x<0 or y<0 or x+w>W or y+h>H or (x,y,w,h)==(0,0,W,H):
        raise ValueError('Valid ROI and background required')
    if max(H,W)>128: raise ValueError('CPU contour max 128 pixels per side')
    blank=np.zeros((H,W),bool)
    def abstain(reason):
        return {'layers':blank.astype(np.uint8),'foreground':blank.copy(),'regions':[], 'mode':'roi_only_motriz_cpu','known_fraction':0.,'review_state':'abster','reason':reason}
    gray=np.floor(rgb.astype(float)@np.array([.299,.587,.114])+.5).astype(np.uint8)
    if int(gray.max())-int(gray.min())<18: return abstain('contrast_insufficient')
    out=motor.executar({'imagem':rgb})
    if out.get('estado')!='contorno_candidato': return abstain(out.get('estado','motor_error'))
    area=out['area']; a,b,c,d=out['bbox']
    if not(x<=a<c<=x+w and y<=b<d<=y+h) or not(0<a<c<W and 0<b<d<H):
        return abstain('outside_roi_or_clipped')
    binary=gray>motor.otsu(gray)
    regs=motor.components(binary)+motor.components(~binary)
    found=[v for v in regs if v[0]==area and v[1]==out['bbox']]
    if len(found)!=1: return abstain('component_mismatch')
    # Interior holes are opposite polarity; reject competing same-polarity bodies.
    polarity=bool(binary[found[0][2]][0])
    if any(v[0]>=max(16,area*.10) and v[1]!=out['bbox'] and bool(binary[v[2]][0])==polarity and x<=v[1][0]<v[1][2]<=x+w and y<=v[1][1]<v[1][3]<=y+h for v in regs):
        return abstain('multiple_subjects')
    m=found[0][2]
    row={'bbox_px':[a,b,c-a,d-b],'area_px':int(area),'image_fraction':area/(H*W),'distance_m':None,'width_approx_m':None,'depth_coverage':None,'layer':None,'contour_pixel_corners':out['contorno'],'holes_count':out['holes_count']}
    return {'layers':blank.astype(np.uint8),'foreground':m,'regions':[row], 'mode':'roi_only_motriz_cpu','known_fraction':0.,'review_state':'candidate','depth_claim':None, 'motor_version':'0.1.1'}
