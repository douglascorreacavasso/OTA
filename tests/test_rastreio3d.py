"""Real photograph sequence with controlled synthetic motion; analytic associations."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from skimage import data
from ota.cena3d import Camera, analyze_frame
from ota.visao3d import stereo_depth
from ota.rastreio3d import SpatialTracker


def run(out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    left,right,_=data.stereo_motorcycle()
    cam=Camera(994.978,994.978,311.193,254.877)
    _,z=stereo_depth(left,right,cam.fx,.193001,31.086)
    tracker=SpatialTracker(fixed_camera=True,gate_px=45)
    frames=[]; prev={}; common=0; errors=[]
    for k in range(5):
        shift=4*k
        # Digitally translate a real image and its estimated depth, not a real video.
        rgb=np.roll(left,shift,axis=1); dep=np.roll(z,shift,axis=1)
        rgb[:,:shift]=0; dep[:,:shift]=np.nan
        scene=analyze_frame(rgb,source='photo',depth=dep,camera=cam)
        tracks=tracker.update(scene,k*.2)
        assert tracks
        overlay=rgb.copy(); current={r['track_id']:r for r in tracks}
        for r in tracks:
            x,y,w,h=map(int,r['bbox_px']); i=r['track_id']
            cv2.rectangle(overlay,(x,y),(x+w-1,y+h-1),(255,180,0),2)
            cv2.putText(overlay,str(i),(x,max(15,y)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,0),2)
            if i in prev:
                common+=1; errors.append(abs(r['velocity_px_s'][0]-20))
        assert cv2.imwrite(str(out/f'{k:02d}_antes.png'),cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
        assert cv2.imwrite(str(out/f'{k:02d}_depois.png'),cv2.cvtColor(overlay,cv2.COLOR_RGB2BGR))
        frames.append(tracks); prev=current
    assert common>=4 and np.median(errors)<5
    (out/'trajetorias.json').write_text(json.dumps(frames,indent=2),encoding='utf-8')
    print(f'Real photo, synthetic shift: {common} consecutive associations; median horizontal velocity error {np.median(errors):.3f} px/s')
    def scene(xs,metric=True):
        return dict(source='camera',mode='metric_calibrated' if metric else 'relative_mono',regions=[dict(bbox_px=[x,10,10,10],center_xyz_m=[x/100,0,2]) for x in xs])
    tr=SpatialTracker(fixed_camera=True,max_gap=1.1)
    a=tr.update(scene([10,90]),0); ids=[r['track_id'] for r in a]
    assert [r['track_id'] for r in tr.update(scene([30,70]),.5)]==ids
    assert [r['track_id'] for r in tr.update(scene([50,50]),1)]==ids
    assert [r['track_id'] for r in tr.update(scene([30,70]),1.5)]==ids[::-1]
    assert tr.update(scene([]),2)==[]
    r=tr.update(scene([90]),2.5)[0]; assert r['track_id']==ids[0]
    assert abs(r['speed_m_s']-.2)<1e-8
    r=tr.update(scene([90],False),3)[0]; assert r['speed_m_s'] is None and r['center_xyz_m'] is None
    r=tr.update(scene([90]),3.5)[0]; assert r['speed_m_s'] is None
    r=tr.update(scene([90]),5)[0]; assert r['track_id'] not in ids
    try: tr.update(scene([90]),5)
    except ValueError: pass
    else: raise AssertionError('Duplicate timestamp accepted')
    mobile=SpatialTracker(); assert mobile.update(scene([10]),0)[0]['center_xyz_m'] is None
    print('Controlled crossing, occlusion, expiry, metric isolation and timestamps: PASS')


if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--out',default='resultados_rastreio3d'); a=p.parse_args(); run(a.out)
