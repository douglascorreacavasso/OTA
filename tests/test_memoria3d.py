"""Actual stereo photographs and checkpoint recovery checks."""
import argparse
import json
from pathlib import Path
import numpy as np
from skimage import data
from ota.cena3d import Camera
from ota.visao3d import stereo_depth
from ota.memoria3d import SpatialMemory


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    left,right,_=data.stereo_motorcycle()
    fx,cx,cy,dx,b=994.978,311.193,254.877,31.086,.193001
    a=Camera(fx,fx,cx,cy); c=Camera(fx,fx,cx+dx,cy)
    _,zl=stereo_depth(left,right,fx,b,dx)
    _,zr=stereo_depth(right[:,::-1].copy(),left[:,::-1].copy(),fx,b,dx)
    zr=zr[:,::-1].copy(); pose=np.eye(4); pose[0,3]=b
    continuous=SpatialMemory('motorcycle'); continuous.add(left,zl,a,np.eye(4),'left')
    first=continuous.export_ply(out/'antes.ply'); continuous.save(out/'memoria.npz')
    recovered=SpatialMemory.load(out/'memoria.npz',expected_map_id='motorcycle')
    for u,v in zip(continuous.points(),recovered.points()): np.testing.assert_array_equal(u,v)
    try: recovered.add(left,zl,a,np.eye(4),'left')
    except ValueError: pass
    else: raise AssertionError('Duplicate accepted after restart')
    for m in (continuous,recovered): m.add(right,zr,c,pose,'right')
    for u,v in zip(continuous.points(),recovered.points()): np.testing.assert_array_equal(u,v)
    total=recovered.export_ply(out/'depois.ply'); shared=recovered.export_ply(out/'confirmados.ply',2)
    center=recovered.points(2)[0][0]; xyz,_,hits,dist=recovered.nearby(center,.15,2)
    assert len(xyz)>0 and np.all(hits>=2) and np.all(dist<=.15) and np.all(np.diff(dist)>=0)
    recovered.save(out/'memoria.npz'); again=SpatialMemory.load(out/'memoria.npz',expected_map_id='motorcycle')
    for u,v in zip(recovered.points(),again.points()): np.testing.assert_array_equal(u,v)
    try: SpatialMemory.load(out/'memoria.npz',expected_map_id='other')
    except ValueError: pass
    else: raise AssertionError('Wrong map accepted')
    with np.load(out/'memoria.npz',allow_pickle=False) as f: fields={k:f[k] for k in f.files}
    fields['hits'][0]=0; np.savez(out/'invalid.npz',**fields)
    try: SpatialMemory.load(out/'invalid.npz',expected_map_id='motorcycle')
    except ValueError: pass
    else: raise AssertionError('Invalid support accepted')
    (out/'invalid.npz').unlink()
    empty=SpatialMemory('empty'); empty.save(out/'empty.npz')
    assert len(SpatialMemory.load(out/'empty.npz',expected_map_id='empty').points()[0])==0
    metrics=dict(first_voxels=first,total_voxels=total,shared_voxels=shared,nearby_voxels=len(xyz),checkpoint_bytes=(out/'memoria.npz').stat().st_size,exact_restart=True)
    (out/'metricas.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
    print(json.dumps(metrics)); print('Restart, duplicate, map identity, corrupt support, empty state and radius query: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_memoria3d'); a=p.parse_args(); run(a.out)
