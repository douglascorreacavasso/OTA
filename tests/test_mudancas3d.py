import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.visao3d import stereo_depth
from ota.mudancas3d import compare_depth, render, UNKNOWN, STABLE, NEARER, FARTHER


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,_=data.stereo_motorcycle()
    _,z=stereo_depth(l,r,994.978,.193001,31.086)
    base=compare_depth(z,z,fixed_camera=True)
    assert not base['regions'] and base['counts']['stable']==int(np.isfinite(z).sum())
    # Real photo and estimated depth; modifications below are synthetic, not a real second capture.
    current=z.copy(); h,w=z.shape
    a=np.zeros(z.shape,bool); a[100:170,240:320]=True
    b=np.zeros(z.shape,bool); b[200:260,340:420]=True
    valid=np.isfinite(z)&(z>0); a &= valid; b &= valid
    current[a]-=.25; current[b]+=.35
    current[:20]=np.nan
    result=compare_depth(z,current,fixed_camera=True)
    assert a.sum()>100 and b.sum()>100
    assert np.mean(result["labels"][a]==NEARER)>.98 and np.mean(result["labels"][b]==FARTHER)>.98
    assert not np.any((result["labels"]==NEARER)&~a) and not np.any((result["labels"]==FARTHER)&~b)
    assert np.all(result['labels'][:20]==UNKNOWN)
    for name,im in [('foto',l),('sem_mudancas',render(l,base)),('mudancas_simuladas',render(l,result))]:
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    metrics={k:v for k,v in result.items() if k!='labels'}
    metrics['injected_nearer']=int(a.sum()); metrics['injected_farther']=int(b.sum())
    (out/'metricas.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8'); print(json.dumps(metrics))
    x=np.full((32,32),2.); y=x.copy(); y[1,1]=1.; y[5:15,5:15]=1.; y[20:30,20:30]=3.; y[0]=np.nan; y[2,2]=2.01
    m=np.ones(x.shape,bool); m[3,3]=False
    q=compare_depth(x,y,fixed_camera=True,valid_mask=m)
    assert q['labels'][1,1]==UNKNOWN and q['labels'][2,2]==STABLE and q['labels'][3,3]==UNKNOWN
    assert q['counts']['nearer']==100 and q['counts']['farther']==100
    assert compare_depth(x,np.full_like(x,np.nan),fixed_camera=True)['counts']['unknown']==x.size
    for args in [dict(fixed_camera=False),dict(fixed_camera=True,valid_mask=x),dict(fixed_camera=True,absolute_m=0)]:
        try: compare_depth(x,y,**args)
        except ValueError: pass
        else: raise AssertionError('Invalid input accepted')
    print('PASS: identity, injected changes, noise, missing data, small regions, mask and alignment guard')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_mudancas3d'); a=p.parse_args(); run(a.out)
