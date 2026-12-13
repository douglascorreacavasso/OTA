"""OTA v3: dominant metric planes with held-out validation; no semantic guesses."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .cena3d import Camera, project_depth, analyze_frame, export_scene
from .visao3d import stereo_depth


def detect_planes(depth, camera, *, threshold=.035, min_fraction=.08,
                  max_planes=3, trials=400, seed=17, gravity=None):
    if not np.isfinite([threshold,min_fraction]).all() or threshold<=0 or not 0<min_fraction<=1 or not 1<=max_planes<=8 or not 1<=trials<=5000:
        raise ValueError('Invalid plane parameters')
    g=None
    if gravity is not None:
        g=np.asarray(gravity,dtype=float)
        if g.shape!=(3,) or not np.isfinite(g).all() or np.linalg.norm(g)<1e-8:
            raise ValueError('Invalid gravity direction')
        g=g/np.linalg.norm(g)
    xyz=project_depth(depth,camera)
    valid=np.isfinite(xyz).all(axis=-1)
    labels=np.zeros(valid.shape,np.uint8)
    ids=np.flatnonzero(valid)
    rng=np.random.default_rng(seed)
    allpts=xyz.reshape(-1,3)
    minimum=max(60,int(np.ceil(len(ids)*min_fraction)))
    planes=[]
    for index in range(1,max_planes+1):
        if len(ids)<minimum: break
        subset=rng.choice(ids,min(6000,len(ids)),replace=False)
        pts=allpts[subset].astype(float)
        train,hold=pts[::2],pts[1::2]
        if len(hold)<30: break
        best=None; count=0
        for _ in range(trials):
            a,b,c=train[rng.choice(len(train),3,replace=False)]
            n=np.cross(b-a,c-a); norm=np.linalg.norm(n)
            if norm<1e-7: continue
            n/=norm; offset=-n@a
            k=int(np.count_nonzero(np.abs(train@n+offset)<=threshold))
            if k>count: best=(n,offset); count=k
        if best is None: break
        n,offset=best
        for _ in range(2):
            inliers=train[np.abs(train@n+offset)<=threshold]
            if len(inliers)<30: break
            center=inliers.mean(axis=0)
            _,s,vt=np.linalg.svd(inliers-center,full_matrices=False)
            if s[1]<1e-5: break
            n=vt[-1]; offset=-n@center
        hold_support=float(np.mean(np.abs(hold@n+offset)<=threshold))
        if hold_support<min_fraction: break
        err=np.abs(allpts[ids]@n+offset)
        mask=err<=threshold
        if int(mask.sum())<minimum: break
        if offset<0: n=-n; offset=-offset
        orientation='unknown'
        if g is not None:
            alignment=abs(float(n@g))
            orientation='horizontal_candidate' if alignment>=.94 else ('vertical_candidate' if alignment<=.26 else 'inclined_candidate')
        labels.ravel()[ids[mask]]=index
        planes.append(dict(id=index,normal=n.tolist(),offset_m=float(offset),orientation=orientation,
                           pixels=int(mask.sum()),fraction_valid=float(mask.sum()/valid.sum()),
                           heldout_support_remaining=hold_support,median_residual_m=float(np.median(err[mask]))))
        ids=ids[~mask]
    return labels,planes


def save_planes(rgb,labels,planes,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    palette=np.array([[0,0,0],[0,210,255],[255,140,40],[100,240,120],[180,100,255],[255,80,120],[90,150,255],[230,230,90],[150,220,220]],np.uint8)
    mask=labels>0; overlay=rgb.copy()
    overlay[mask]=(.5*rgb[mask]+.5*palette[labels[mask]]).astype(np.uint8)
    for name,im in [('planos',overlay),('planos_mascara',palette[labels])]:
        if not cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR)):
            raise OSError('Cannot save plane image')
    (out/'planos.json').write_text(json.dumps({'planes':planes,'unclassified_fraction':float((~mask).mean())},indent=2),encoding='utf-8')


def main():
    from PIL import Image,ImageOps
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('image'); p.add_argument('--right'); p.add_argument('--depth-npy')
    p.add_argument('--intrinsics',type=float,nargs=4,required=True)
    p.add_argument('--baseline-m',type=float); p.add_argument('--doffs',type=float,default=0)
    p.add_argument('--gravity',type=float,nargs=3); p.add_argument('--threshold',type=float,default=.035)
    p.add_argument('--out',default='resultado_planos3d'); a=p.parse_args()
    if bool(a.right)==bool(a.depth_npy): p.error('Choose --right or --depth-npy')
    def read(path):
        with Image.open(path) as im: return np.array(ImageOps.exif_transpose(im).convert('RGB'))
    rgb=read(a.image); cam=Camera(*a.intrinsics)
    if a.right:
        if a.baseline_m is None: p.error('Stereo requires baseline')
        _,depth=stereo_depth(rgb,read(a.right),cam.fx,a.baseline_m,a.doffs)
    else: depth=np.load(a.depth_npy,allow_pickle=False)
    scene=analyze_frame(rgb,source='photo',depth=depth,camera=cam)
    export_scene(rgb,scene,a.out)
    labels,planes=detect_planes(depth,cam,threshold=a.threshold,gravity=a.gravity)
    save_planes(rgb,labels,planes,a.out)
    print(json.dumps(planes,indent=2))


if __name__=='__main__': main()
