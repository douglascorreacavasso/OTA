"""Frozen synthetic model on one public calibrated Middlebury scene (not trained here)."""
import json
from skimage import data
import numpy as np
from ota.cena3d import Camera
from ota.pipeline3d import process_frame
from ota.visao3d import stereo_depth
from ota.qualidade_neural import features
from train import metrics

left,right,truth=data.stereo_motorcycle()
camera=Camera(994.978,994.978,311.193,254.877)
_,z=stereo_depth(left,right,camera.fx,.193001,31.086)
r=process_frame(left,source='photo',camera=camera,depth=z,neural_quality=True)
m=r['quality']['usable'] &np.isfinite(truth)&(truth>0)
ref=camera.fx*.193001/(truth[m]+31.086)
y=np.abs(z[m]-ref)>np.maximum(.03,.04*ref)
s=r['quality']['neural_advisory']['suspect'][m]
f=features(left,z)[m]
print(json.dumps(dict(dataset='Middlebury Motorcycle via scikit-image',scene_count=1,n=int(m.sum()),
 bad_pixels=int(y.sum()),neural=metrics(s,y),residual_5=metrics(f[:,3]>=.05199039101600646,y),
 local_spread_11=metrics(f[:,5]>=1.,y),frozen=True),indent=2))
