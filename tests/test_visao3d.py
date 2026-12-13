import argparse
from pathlib import Path
import numpy as np
from skimage import data
from ota.visao3d import analyze, save_result, stereo_depth, MonocularDepth


def run(out, mono=False, download=False):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    l,r,truth=data.stereo_motorcycle()
    d,z=stereo_depth(l,r,994.978,.193001,31.086)
    valid=np.isfinite(d)&np.isfinite(truth)&(truth>0)
    coverage=float(valid.sum()/np.sum(np.isfinite(truth)&(truth>0)))
    mae=float(np.mean(np.abs(d[valid]-truth[valid])))
    z_true=994.978*.193001/(truth[valid]+31.086)
    depth_mae=float(np.mean(np.abs(z[valid]-z_true)))
    result=analyze(l,metric_depth=z,focal_px=994.978)
    save_result(l,result,out/'motorcycle')
    print(f'Stereo real: coverage={coverage:.3f}, disparity MAE={mae:.3f} px, depth MAE={depth_mae:.3f} m')
    assert coverage>.45 and mae<4 and depth_mae<.3
    assert np.isnan(z[~np.isfinite(d)]).all() and result['regions']
    # Different real photographs, manually selected ROI; no ground-truth mask.
    for name,rgb,roi in [('astronaut',data.astronaut(),(35,15,440,485)),('coffee',data.coffee(),(130,35,360,330))]:
        result=analyze(rgb,roi=roi)
        save_result(rgb,result,out/name)
        fraction=result['foreground'].mean()
        print(f'{name}: ROI foreground fraction={fraction:.3f}; no metric depth')
        assert .01<fraction<.9 and all(x['distance_m'] is None for x in result['regions'])
        assert not result['layers'].any()
    flat=analyze(l,near_score=np.ones(l.shape[:2]))
    assert not flat['foreground'].any() and flat['known_fraction']==0
    bad=analyze(l,near_score=np.full(l.shape[:2],np.nan))
    assert not bad['foreground'].any()
    if mono:
        model=MonocularDepth(download=download)
        for name,rgb in [('astronaut',data.astronaut()),('coffee',data.coffee()),('motorcycle',l)]:
            result=analyze(rgb,near_score=model.predict(rgb))
            save_result(rgb,result,out/(name+'_mono'))
            assert result['known_fraction']>.9 and result['regions'] and all(x['distance_m'] is None for x in result['regions'])
        print('Monocular inference smoke test passed (not depth accuracy).')
    else: print('Monocular model: NOT RUN')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_visao3d'); p.add_argument('--mono',action='store_true'); p.add_argument('--download-model',action='store_true'); a=p.parse_args(); run(a.out,a.mono,a.download_model)
