"""OTA: robust directional light hypotheses using a matrix of normal samples."""
import cv2
import numpy as np

def fit(rgb,mask,normals,exclude=None):
    m=np.asarray(mask,bool).copy();n=np.asarray(normals,np.float32)
    if exclude is not None:m&=~np.asarray(exclude,bool)
    m=cv2.erode(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
    y=(rgb.astype(np.float32)/255)**2.2@np.array([.2126,.7152,.0722],np.float32)
    # Reject saturated highlights; smooth texture only for hypothesis ranking.
    m&=(rgb.max(2)<250);den=cv2.GaussianBlur(m.astype(np.float32),(0,0),2)
    def smooth(q):return cv2.GaussianBlur(q*m,(0,0),2)/np.maximum(den,1e-6)
    if m.sum()<64 or np.std(y[m])<.003:return dict(status='ambiguous',direction=None,score=None,matrix=[])
    target=smooth(y)[m];results=[]
    for elev in (25,45,65):
        for az in range(0,360,30):
            a,e=np.deg2rad([az,elev]);L=np.array([np.cos(e)*np.cos(a),np.cos(e)*np.sin(a),np.sin(e)])
            x=smooth(np.maximum(0,n@L))[m];X=np.stack([np.ones_like(x),x],1);weights=np.ones_like(x)
            for _ in range(4):
                q=np.linalg.lstsq(X*weights[:,None],target*weights,rcond=None)[0];q=np.maximum(q,0);res=target-X@q;weights=np.sqrt(np.minimum(1,.025/np.maximum(abs(res),1e-6)))
            loss=float(np.mean(np.minimum(abs(res),.12)));results.append(dict(azimuth=az,elevation=elev,direction=L.tolist(),loss=loss,gain=float(q[1])))
    results.sort(key=lambda q:q['loss']);best=results[0];far=[q for q in results if np.dot(q['direction'],best['direction'])<.7];margin=far[0]['loss']-best['loss'] if far else 0
    base=float(np.mean(np.minimum(abs(target-np.median(target)),.12)));gain=1-best['loss']/max(base,1e-8)
    ok=bool(gain>.20 and margin>.002 and best['gain']>.01)
    return dict(status='candidate' if ok else 'ambiguous',direction=best['direction'] if ok else None,score=gain,margin=margin,matrix=results)
