"""Appearance retrieval from reference patches using established scikit-image descriptors."""
import numpy as np
import cv2
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops

def describe(rgb):
    a=np.asarray(rgb)
    if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<32 or a.shape[0]*a.shape[1]>1920*1080:
        raise ValueError("RGB uint8 reference patch required")
    # Use central square; caller must supply an isolated material patch.
    h,w=a.shape[:2];s=min(h,w);a=a[(h-s)//2:(h-s)//2+s,(w-s)//2:(w-s)//2+s]
    a=cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA if s>=128 else cv2.INTER_LINEAR)
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    parts=[]
    for radius in (1,3):
        lbp=local_binary_pattern(g,8,radius,method="uniform")[radius:-radius,radius:-radius]
        hist=np.bincount(lbp.astype(int).ravel(),minlength=10).astype(float);parts.extend(hist/hist.sum())
    mat=graycomatrix(g//16,[1,4],[0,np.pi/4,np.pi/2,3*np.pi/4],levels=16,symmetric=True,normed=True)
    for name in ("contrast","homogeneity","energy","correlation"):
        p=graycoprops(mat,name)
        if name=="contrast":p=p/225.
        if name=="correlation":p=(p+1)/2
        parts.extend(p.ravel())
    lab=cv2.cvtColor(a,cv2.COLOR_RGB2LAB)
    parts.extend(np.median(lab.reshape(-1,3),axis=0)/255.)
    return np.asarray(parts,dtype=np.float32)

def match(rgb,references,*,k=3):
    if type(k) is not int or not 1<=k<=20 or not isinstance(references,dict) or not 1<=len(references)<=128:
        raise ValueError("Bounded labeled references required")
    q=describe(rgb);out=[]
    for label,image in references.items():
        if not isinstance(label,str) or not label.strip():raise ValueError("Reference label required")
        d=float(np.sqrt(np.mean((q-describe(image))**2)))
        out.append({"reference_label":label,"descriptor_distance":d})
    out.sort(key=lambda r:(r["descriptor_distance"],r["reference_label"]))
    return {"schema":"ota.texture-reference.v1","matches":out[:k],"material_identity_verified":False,
            "physical_properties_verified":False,"requires_review":True}
