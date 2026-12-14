import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.cena3d import Camera
from ota.visao3d import stereo_depth
from ota.semantica3d import describe, overlay, SemanticModel


def run(out, mono=False, download=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,_=data.stereo_motorcycle(); cam=Camera(994.978,994.978,311.193,254.877)
    _,z=stereo_depth(l,r,cam.fx,.193001,31.086)
    # Injected geometric regions in an actual photograph; NOT semantic ground truth.
    labels=np.zeros(z.shape,np.int32); labels[:,z.shape[1]//2:]=1
    scores=np.full(z.shape,.9); scores[:20]=.2; scores[20:25]=np.nan
    labels[25:30]=999; labels[40,40]=2
    names={0:'fixture A',1:'fixture B',2:'tiny fixture'}
    result=describe(l,labels,scores,names,depth=z,camera=cam)
    assert len(result['regions'])==2 and np.all(result['labels'][:30]==-1) and result['labels'][40,40]==-1
    for region in result['regions']:
        valid=z[result['labels']==region['class_id']]; valid=valid[np.isfinite(valid)&(valid>0)]
        assert region['depth_coverage']>=.5
        assert abs(region['distance_m']-np.median(valid))<1e-5
    relative=describe(l,labels,scores,names)
    assert all(r['distance_m'] is None and r['width_approx_m'] is None for r in relative['regions'])
    bad=describe(l,labels,np.zeros_like(scores),names,depth=z)
    assert bad['unknown_fraction']==1 and not bad['regions']
    def save(name,rgb,res):
        for tag,img in [('antes',rgb),('depois',overlay(rgb,res))]:
            assert cv2.imwrite(str(out/f'{name}_{tag}.png'),cv2.cvtColor(img,cv2.COLOR_RGB2BGR))
        (out/f'{name}.json').write_text(json.dumps({k:v for k,v in res.items() if k!='labels'},indent=2),encoding='utf-8')
    save('fixture_motorcycle',l,result)
    print('Injected-label geometry, unknown labels, low confidence, tiny regions and missing depth: PASS')
    print('Fixture unknown fraction:',result['unknown_fraction'])
    if mono:
        model=SemanticModel(download=download)
        for name,img in [('astronaut',data.astronaut()),('coffee',data.coffee()),('motorcycle',l)]:
            ids,confidence,names=model.predict(img)
            res=describe(img,ids,confidence,names,depth=z if name=='motorcycle' else None,camera=cam if name=='motorcycle' else None)
            save(name,img,res)
            print(name, [r['label'] for r in res['regions'][:5]],res['unknown_fraction'])
        print('Semantic inference smoke test only; no accuracy claim')
    else: print('Semantic neural model: NOT RUN')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_semantica3d'); p.add_argument('--model',action='store_true'); p.add_argument('--download-model',action='store_true'); a=p.parse_args(); run(a.out,a.model,a.download_model)
