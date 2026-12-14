import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.cena3d import Camera
from ota.visao3d import stereo_depth
from ota.pose3d import estimate_pose
from ota.fusao3d import SceneFusion


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    left,right,_=data.stereo_motorcycle()
    fx,cx,cy,dx,b=994.978,311.193,254.877,31.086,.193001
    a=Camera(fx,fx,cx,cy); c=Camera(fx,fx,cx+dx,cy)
    _,z=stereo_depth(left,right,fx,b,dx)
    result=estimate_pose(left,z,right,a,c)
    assert result['accepted'],result
    p=result['reference_from_current']; error=float(np.linalg.norm(p[:3,3]-[b,0,0]))
    angle=float(np.degrees(np.arccos(np.clip((np.trace(p[:3,:3])-1)/2,-1,1))))
    assert error<.04 and angle<2
    print('Real stereo:',result['matches'],result['inliers'],'heldout',result['heldout_support'],'translation error m',error,'rotation error deg',angle)
    _,zr=stereo_depth(right[:,::-1].copy(),left[:,::-1].copy(),fx,b,dx)
    fusion=SceneFusion(); fusion.add(left,z,a,np.eye(4),'left'); fusion.export_ply(out/'antes.ply')
    fusion.add(right,zr[:,::-1].copy(),c,p,'right'); n=fusion.export_ply(out/'depois.ply'); shared=fusion.export_ply(out/'compartilhados.ply',2)
    assert shared>100
    result['reference_from_current']=p.tolist(); result.update(translation_error_m=error,rotation_error_deg=angle,fused_voxels=n,shared_voxels=shared)
    (out/'metricas.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    for name,img in [('esquerda',left),('direita',right)]:
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
    assert not estimate_pose(left,z,np.zeros_like(right),a,c)['accepted']
    assert not estimate_pose(left,np.full_like(z,np.nan),right,a,c)['accepted']
    assert not estimate_pose(left,z,data.astronaut(),a,Camera(500,500,256,256))['accepted']
    same=estimate_pose(left,z,left,a,a); assert same['accepted'] and np.linalg.norm(same['reference_from_current']-np.eye(4))<.001
    print('Blank image, missing depth, unrelated real photograph, identity pose: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_pose3d'); args=p.parse_args(); run(args.out)
