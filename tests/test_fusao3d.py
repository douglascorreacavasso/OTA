"""Two actual calibrated photographs plus analytic and failure cases."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from skimage import data
from ota.cena3d import Camera
from ota.visao3d import stereo_depth
from ota.fusao3d import SceneFusion


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    left,right,_=data.stereo_motorcycle()
    fx,cx,cy,dx,b=994.978,311.193,254.877,31.086,.193001
    _,zl=stereo_depth(left,right,fx,b,dx)
    # Reverse both images and swap them to keep positive disparity convention.
    _,zr=stereo_depth(right[:,::-1].copy(),left[:,::-1].copy(),fx,b,dx)
    zr=zr[:,::-1].copy()
    m=SceneFusion(); pose=np.eye(4)
    a=m.add(left,zl,Camera(fx,fx,cx,cy),pose,'left'); m.export_ply(out/'antes.ply')
    pose[0,3]=b
    c=m.add(right,zr,Camera(fx,fx,cx+dx,cy),pose,'right')
    n=m.export_ply(out/'depois.ply'); shared=m.export_ply(out/'confirmados.ply',2)
    assert n>=a['map_voxels'] and shared>100 and shared<=min(a['frame_voxels'],c['frame_voxels'])
    xyz,rgb,hits=m.points(); assert np.isfinite(xyz).all() and hits.max()==2 and np.all(hits>=1)
    for name,im in [('esquerda',left),('direita',right)]:
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    metrics={'left':a,'right':c,'shared_voxels':shared,'total_voxels':n}
    (out/'metricas.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics))
    # A known translated camera observes the same point in world coordinates.
    rgb=np.full((20,20,3),120,np.uint8); z=np.full((20,20),np.nan,np.float32)
    z[10,10]=2; cam=Camera(100,100,10,10); f=SceneFusion(voxel_m=.1,max_voxels=1)
    p=np.eye(4); f.add(rgb,z,cam,p,'a',stride=1)
    z[:]=np.nan; z[10,9]=2; p[0,3]=.02
    f.add(rgb,z,cam,p,'b',stride=1)
    pts,_,hits=f.points(2); assert len(pts)==1 and hits[0]==2
    np.testing.assert_allclose(pts[0],[0,0,2],atol=1e-7)
    for invalid_pose,frame in [(p,'b'),(np.diag([-1,1,1,1]),'c')]:
        try: f.add(rgb,z,cam,invalid_pose,frame,stride=1)
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    z[10,9]=4
    try: f.add(rgb,z,cam,p,'c',stride=1)
    except OverflowError: pass
    else: raise AssertionError('Voxel limit ignored')
    assert f.points()[2].tolist()==[2]
    f.add(rgb,z,cam,p,'c',stride=1,static_mask=np.zeros(z.shape,bool))
    assert f.points()[2].tolist()==[2]
    print('Known pose, duplicate ID, invalid rotation, atomic capacity and static mask: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_fusao3d'); a=p.parse_args(); run(a.out)
