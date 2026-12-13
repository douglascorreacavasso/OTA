"""Real stereo reference and analytic ground/wall tests for OTA v3."""
import argparse
from pathlib import Path
import numpy as np
from skimage import data
from ota.cena3d import Camera, project_depth, analyze_frame, export_scene
from ota.visao3d import stereo_depth
from ota.planos3d import detect_planes, save_planes


def run(out):
    out=Path(out)
    cam=Camera(994.978,994.978,311.193,254.877)
    l,r,truth=data.stereo_motorcycle()
    d,z=stereo_depth(l,r,cam.fx,.193001,31.086)
    labels,planes=detect_planes(z,cam)
    assert planes and not labels[~np.isfinite(z)].any()
    zref=np.where(np.isfinite(truth)&(truth>0),cam.fx*.193001/(truth+31.086),np.nan)
    xyz=project_depth(zref,cam)
    for plane in planes:
        pts=xyz[(labels==plane['id']) & np.isfinite(zref)]
        assert len(pts)>100
        residual=float(np.median(np.abs(pts@plane['normal']+plane['offset_m'])))
        assert residual<.08
        print(f"Real plane {plane['id']}: {plane['pixels']} pixels; heldout {plane['heldout_support_remaining']:.3f}; reference median residual {residual:.4f} m")
    export_scene(l,analyze_frame(l,source='photo',depth=z,camera=cam),out/'motorcycle')
    save_planes(l,labels,planes,out/'motorcycle')
    # Known horizontal ground and vertical wall, plus invalid depth.
    cam=Camera(120,120,80,40); y,x=np.indices((120,160))
    z=np.full((120,160),4.,np.float32)
    floor=y>75; z[floor]=120./(y[floor]-40)
    z[:5]=np.nan
    labels,planes=detect_planes(z,cam,threshold=.012,min_fraction=.1,gravity=(0,1,0))
    assert {p['orientation'] for p in planes}=={'horizontal_candidate','vertical_candidate'}
    for p in planes:
        expected=floor if p['orientation']=='horizontal_candidate' else ~floor & np.isfinite(z)
        mask=labels==p['id']; iou=(mask&expected).sum()/(mask|expected).sum()
        assert iou>.98
        print(f"Analytic {p['orientation']}: IoU {iou:.4f}")
    assert not labels[:5].any()
    empty,none=detect_planes(np.full((20,20),np.nan),cam)
    assert not none and not empty.any()
    print('Invalid depth and empty scene: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_planos3d'); a=p.parse_args(); run(a.out)
