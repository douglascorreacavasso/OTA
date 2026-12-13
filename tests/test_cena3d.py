"""Reproducible real stereo scene + analytic geometry checks."""
import argparse
from pathlib import Path
import numpy as np
from skimage import data
from ota.visao3d import stereo_depth
from ota.cena3d import Camera, project_depth, analyze_frame, export_scene


def run(out):
    out=Path(out)
    left,right,truth=data.stereo_motorcycle()
    # Middlebury Motorcycle calibration as distributed by scikit-image.
    camera=Camera(994.978,994.978,311.193,254.877)
    d,z=stereo_depth(left,right,camera.fx,.193001,31.086)
    result=analyze_frame(left,source='photo',depth=z,camera=camera)
    xyz=result['xyz']; valid=np.isfinite(z)
    y,x=np.indices(z.shape)
    reproj_x=xyz[...,0][valid]*camera.fx/z[valid]+camera.cx
    reproj_y=xyz[...,1][valid]*camera.fy/z[valid]+camera.cy
    err=max(float(np.max(np.abs(reproj_x-x[valid]))),float(np.max(np.abs(reproj_y-y[valid]))))
    assert err<.001 and np.isnan(xyz[~valid]).all()
    scene=result['scene_mask']
    assert set(np.unique(scene))=={0,1,2} and np.all(scene[~valid]==0)
    truth_valid=np.isfinite(truth)&(truth>0)&valid
    truth_z=camera.fx*.193001/(truth[truth_valid]+31.086)
    mae=float(np.mean(np.abs(z[truth_valid]-truth_z)))
    assert mae<.3
    vertices=export_scene(left,result,out/'motorcycle')
    assert vertices==int(valid[::2,::2].sum()) and vertices>1000
    with (out/'motorcycle'/'cena.ply').open() as f:
        lines=f.readlines()
    assert f'element vertex {vertices}\n' in lines and len(lines)-lines.index('end_header\n')-1==vertices
    print(f'Real stereo: {vertices} vertices; reprojection max {err:.6f} px; depth MAE {mae:.3f} m')
    print('Scene fractions:', {k:round(float((scene==k).mean()),4) for k in (0,1,2)})
    # A calibrated plane and invalid depth values; relative mode must never emit meters.
    fake=np.array([[2.,np.nan],[0.,-1.]],dtype=np.float32)
    points=project_depth(fake,Camera(2,2,1,1)); np.testing.assert_allclose(points[0,0],[-1,-1,2]); assert np.isnan(points.reshape(-1,3)[1:]).all()
    rgb=data.astronaut()
    rel=analyze_frame(rgb,source='photo',roi=(35,15,440,485),camera=Camera(500,500,256,256))
    assert rel['xyz'] is None and rel['regions'] and all(r['distance_m'] is None and r['center_xyz_m'] is None for r in rel['regions'])
    assert not (rel['scene_mask']==1).any()
    export_scene(rgb,rel,out/'astronaut')
    # A subsequent nonmetric run must not expose an old point cloud.
    export_scene(left,analyze_frame(left,source='photo'),out/'motorcycle_stale')
    (out/'motorcycle_stale'/'cena.ply').write_text('stale')
    assert export_scene(left,analyze_frame(left,source='photo'),out/'motorcycle_stale')==0
    assert not (out/'motorcycle_stale'/'cena.ply').exists()
    try: analyze_frame(left,source='screen')
    except ValueError: pass
    else: raise AssertionError('Screen frame not rejected')
    print('Analytic projection, invalids, ROI, relative/metric isolation and stale PLY: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_cena3d'); a=p.parse_args(); run(a.out)
