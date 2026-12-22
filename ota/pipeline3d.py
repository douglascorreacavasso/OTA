"""OTA V12: one physical-frame entry point, with explicit mapping and optional models."""
import json
from pathlib import Path
import cv2
import numpy as np
from .visao3d import rgb_check, stereo_depth
from .cena3d import analyze_frame, export_scene
from .qualidade3d import assess, render
from .planos3d import detect_planes, save_planes
from .semantica3d import describe, overlay
from .grafo3d import build_graph, render_graph
from .pose3d import estimate_pose


def process_frame(rgb, *, source, camera=None, depth=None, right=None,
                  baseline_m=None, doffs=0., near_score=None, depth_model=None,
                  semantic_model=None, roi=None, planes=False, gravity=None,
                  tracker=None, timestamp=None, neural_quality=False):
    """No sensors or downloads. Depth is aligned optical Z in meters if supplied."""
    rgb_check(rgb)
    if source not in ('photo', 'camera'):
        raise ValueError('Physical source required')
    if sum(x is not None for x in (depth,right,near_score,depth_model))>1:
        raise ValueError('Choose one depth source')
    if (tracker is None)!=(timestamp is None):
        raise ValueError('Tracker and timestamp must be supplied together')
    if right is not None:
        if camera is None or baseline_m is None:
            raise ValueError('Stereo requires calibration')
        _,depth=stereo_depth(rgb,right,camera.fx,baseline_m,doffs)
    elif baseline_m is not None:
        raise ValueError('Baseline requires stereo pair')
    quality=assess(rgb,depth) if depth is not None else None
    if neural_quality and quality is not None:
        from .qualidade_neural import advise
        quality['neural_advisory']=advise(rgb,depth,quality['usable'])
    clean=quality['depth'] if quality is not None else None
    scene=analyze_frame(rgb,source=source,depth=clean,near_score=near_score,
                        model=depth_model,roi=roi,camera=camera)
    graph=build_graph({**scene,'regions':scene['regions'][:128]})
    graph['omitted_regions']=max(0,len(scene['regions'])-128)
    result=dict(scene=scene,quality=quality,graph=graph,planes=None,semantic=None,
                tracks=None,depth=clean,stages={'geometry':'ok','graph':'ok',
                'quality':'ok' if quality is not None else 'not_metric',
                'planes':'disabled','semantic':'disabled','tracking':'disabled'})
    if planes:
        if clean is None or camera is None:
            result['stages']['planes']='requires_metric_intrinsics'
        else:
            result['planes']=detect_planes(clean,camera,gravity=gravity)
            result['stages']['planes']='ok'
    if semantic_model is not None:
        ids,scores,names=semantic_model.predict(rgb)
        result['semantic']=describe(rgb,ids,scores,names,depth=clean,camera=camera)
        result['stages']['semantic']='ok'
    if tracker is not None:
        result['tracks']=tracker.update(scene,timestamp)
        result['stages']['tracking']='ok'
    return result


def resolve_pose(reference_rgb, reference_depth, rgb, reference_camera, camera, world_from_reference):
    """Return explicit rejection or a world pose; no fallback identity on failure."""
    base=np.asarray(world_from_reference,dtype=float)
    if base.shape!=(4,4) or not np.isfinite(base).all() or not np.allclose(base[3],[0,0,0,1]) or not np.allclose(base[:3,:3].T@base[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(base[:3,:3]),1,atol=1e-6):
        raise ValueError('Invalid world reference pose')
    estimate=estimate_pose(reference_rgb,reference_depth,rgb,reference_camera,camera)
    return {**estimate,'world_from_camera':base@estimate['reference_from_current'] if estimate['accepted'] else None}


def update_map(result, rgb, camera, pose, frame_id, *, memory=None, volume=None, static_mask):
    """Exactly one destination per call; caller must explicitly mask static pixels.

    Separating commits avoids implying a transaction across two independent maps.
    """
    if (memory is None)==(volume is None):
        raise ValueError('Choose one mapping destination')
    if result['depth'] is None or camera is None or pose is None:
        raise ValueError('Mapping requires metric depth, calibration and accepted pose')
    mask=np.asarray(static_mask)
    if mask.dtype!=bool or mask.shape!=result['depth'].shape:
        raise ValueError('Explicit boolean static mask required')
    if memory is not None:
        return memory.add(rgb,result['depth'],camera,pose,frame_id,static_mask=mask)
    return volume.add(np.where(mask,result['depth'],np.nan),camera,pose,frame_id)


def export_frame(rgb, result, folder):
    """Export to a new directory so stale files cannot impersonate current outputs."""
    folder=Path(folder); folder.mkdir(parents=True,exist_ok=False)
    vertices=export_scene(rgb,result['scene'],folder)
    def image(name,im):
        if not cv2.imwrite(str(folder/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR)):
            raise OSError('Cannot save '+name)
    image('grafo',render_graph(rgb,result['graph']))
    q=result['quality']; sem=result['semantic']
    if q is not None:
        image('qualidade',render(rgb,q))
        advisory=q.get('neural_advisory')
        if advisory and advisory['status']=='experimental_synthetic':
            overlay_advisory=rgb.copy()
            overlay_advisory[advisory['suspect']]=[214,96,255]
            image('qualidade_neural_experimental',overlay_advisory)
    if result['planes'] is not None: save_planes(rgb,*result['planes'],folder)
    if sem is not None: image('semantica',overlay(rgb,sem))
    summary=dict(stages=result['stages'],mode=result['scene']['mode'],vertices=vertices,
                 graph=result['graph'],tracks=result['tracks'],
                 quality={k:q[k] for k in ('counts','valid_fraction','usable_fraction')} if q is not None else None,
                 semantic={k:v for k,v in sem.items() if k!='labels'} if sem is not None else None)
    if q is not None and 'neural_advisory' in q:
        summary['quality']['neural_advisory']={k:v for k,v in q['neural_advisory'].items() if k!='suspect'}
    (folder/'pipeline.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    return summary
