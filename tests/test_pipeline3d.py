import argparse
from pathlib import Path
import numpy as np
from skimage import data
from ota.cena3d import Camera
from ota.pipeline3d import process_frame, resolve_pose, update_map, export_frame
from ota.rastreio3d import SpatialTracker
from ota.memoria3d import SpatialMemory
from ota.volume3d import Volume


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    left,right,_=data.stereo_motorcycle()
    fx,cx,cy,dx,b=994.978,311.193,254.877,31.086,.193001
    cam=Camera(fx,fx,cx,cy); other=Camera(fx,fx,cx+dx,cy)
    result=process_frame(left,source='photo',camera=cam,right=right,baseline_m=b,doffs=dx,planes=True,tracker=SpatialTracker(),timestamp=0)
    assert result['planes'][1] and result['tracks'] and result['graph']['edges']
    assert result['quality']['usable_fraction']<=result['quality']['valid_fraction']
    summary=export_frame(left,result,out/'metric')
    assert summary['vertices']>1000 and summary['stages']['semantic']=='disabled'
    pose=resolve_pose(left,result['depth'],right,cam,other,np.eye(4))
    assert pose['accepted'] and np.linalg.norm(pose['world_from_camera'][:3,3]-[b,0,0])<.04
    memory=SpatialMemory('test'); volume=Volume([-1.5,-1.2,.5],(30,24,50),.1)
    mask=np.ones(left.shape[:2],bool)
    a=update_map(result,left,cam,np.eye(4),'left',memory=memory,static_mask=mask)
    v=update_map(result,left,cam,np.eye(4),'left',volume=volume,static_mask=mask)
    assert a['map_voxels']>1000 and v['surface_evidence']>0
    memory.save(out/'map.npz'); volume.export(out/'volume.npz')
    print('Metric:',summary['vertices'],'vertices;',len(result['planes'][1]),'planes;',len(result['graph']['edges']),'edges;',a['map_voxels'],'map voxels;',v)
    relative=process_frame(left,source='photo',near_score=np.indices(left.shape[:2])[1],planes=True)
    assert relative['depth'] is None and relative['scene']['xyz'] is None and relative['stages']['planes']=='requires_metric_intrinsics'
    assert all(r['distance_m'] is None for r in relative['scene']['regions'])
    export_frame(left,relative,out/'relative')
    assert not (out/'relative'/'cena.ply').exists()
    for call in [lambda: process_frame(left,source='screen'),lambda: process_frame(left,source='photo',depth=result['depth'],near_score=result['depth']),lambda: update_map(relative,left,cam,np.eye(4),'bad',memory=memory,static_mask=mask),lambda: export_frame(left,result,out/'metric')]:
        try: call()
        except (ValueError,FileExistsError): pass
        else: raise AssertionError('Invalid operation accepted')
    print('Relative mode, rejected inputs, metric guard and stale export guard: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_pipeline3d'); a=p.parse_args(); run(a.out)
