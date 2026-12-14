import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.visao3d import stereo_depth
from ota.qualidade3d import assess, render, INVALID, EDGE, DISAGREE, HIGHLIGHT, LOW_TEXTURE


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,truth=data.stereo_motorcycle()
    _,z=stereo_depth(l,r,994.978,.193001,31.086)
    res=assess(l,z); valid=np.isfinite(z)&np.isfinite(truth)&(truth>0)
    ref=994.978*.193001/(truth[valid]+31.086)
    err=np.abs(z[valid]-ref); keep=res['usable'][valid]
    assert keep.any() and (~keep).any() and np.isnan(res['depth'][~res['usable']]).all()
    stats=dict(res['counts'],valid_fraction=res['valid_fraction'],usable_fraction=res['usable_fraction'],reference_pixels=int(valid.sum()),retained_reference_pixels=int(keep.sum()),mae_before_m=float(err.mean()),mae_after_m=float(err[keep].mean()))
    for name,im in [('antes',l),('depois',render(l,res))]:
        assert cv2.imwrite(str(out/(name+'.png')),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
    (out/'metricas.json').write_text(json.dumps(stats,indent=2),encoding='utf-8'); print(json.dumps(stats))
    rgb=np.full((32,32,3),255,np.uint8); z=np.ones((32,32),np.float32); z[:,16:]=2; z[0,0]=np.nan
    alternate=z.copy(); alternate[8,8]=3
    q=assess(rgb,z,alternate=alternate)
    assert q['flags'][0,0]&INVALID and q['flags'][10,15]&EDGE and q['flags'][8,8]&DISAGREE
    assert q['flags'][5,5]&HIGHLIGHT and q['flags'][5,5]&LOW_TEXTURE and q['usable'][5,5]
    assert not q['usable'][8,8] and not q['usable'][10,15]
    empty=assess(rgb,np.full_like(z,np.nan)); assert not empty['usable'].any()
    print('Controlled quality flags, independent disagreement, and missing data: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_qualidade3d'); a=p.parse_args(); run(a.out)
