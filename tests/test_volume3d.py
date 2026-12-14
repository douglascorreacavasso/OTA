import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.cena3d import Camera
from ota.visao3d import stereo_depth
from ota.volume3d import Volume


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cam=Camera(30,30,16,16); depth=np.full((32,32),2.0)
    grid=Volume([-.2,-.2,1],(4,4,30),.1)
    grid.add(depth,cam,np.eye(4),'a')
    labels=grid.labels(); assert np.all(labels[:,:,2]==1) and np.all(labels[:,:,9]==2) and np.all(labels[:,:,20]==0)
    before=labels.copy()
    try: grid.add(depth,cam,np.eye(4),'a')
    except ValueError: pass
    else: raise AssertionError('Duplicate frame accepted')
    np.testing.assert_array_equal(grid.labels(),before)
    grid.add(np.full_like(depth,3.),cam,np.eye(4),'b')
    assert np.all(grid.labels()[:,:,9]==3)
    empty=Volume([-.2,-.2,1],(4,4,30),.1)
    empty.add(np.full_like(depth,np.nan),cam,np.eye(4),'a'); assert not empty.labels().any()
    print('Plane, unknown behind surface, conflict, duplicate and invalid depth: PASS')
    l,r,_=data.stereo_motorcycle(); fx,cx,cy,dx,b=994.978,311.193,254.877,31.086,.193001
    _,zl=stereo_depth(l,r,fx,b,dx)
    _,zr=stereo_depth(r[:,::-1].copy(),l[:,::-1].copy(),fx,b,dx)
    v=Volume([-1.5,-1.2,.5],(60,48,100),.05); p=np.eye(4)
    v.add(zl,Camera(fx,fx,cx,cy),p,'left'); first=v.labels(); v.export(out/'antes.npz')
    p[0,3]=b; v.add(zr[:,::-1].copy(),Camera(fx,fx,cx+dx,cy),p,'right'); after=v.labels(); v.export(out/'depois.npz')
    assert np.all(after[first!=0]!=0) and np.count_nonzero(after)>np.count_nonzero(first)
    palette=np.array([[30,30,35],[45,160,220],[80,225,100],[235,80,70]],np.uint8)
    for name,arr in [('antes',first),('depois',after)]:
        im=palette[arr[:,24,:].T]; im=cv2.resize(im,None,fx=5,fy=5,interpolation=cv2.INTER_NEAREST)
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    assert cv2.imwrite(str(out/'foto.png'),cv2.cvtColor(l,cv2.COLOR_RGB2BGR))
    metrics={name:np.bincount(arr.ravel(),minlength=4).tolist() for name,arr in [('before',first),('after',after)]}
    (out/'metricas.json').write_text(json.dumps(metrics,indent=2)); print(json.dumps(metrics))


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_volume3d'); a=p.parse_args(); run(a.out)
