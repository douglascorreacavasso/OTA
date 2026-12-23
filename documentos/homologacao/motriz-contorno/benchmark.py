"""Authored raster geometry, independent analytic ground truth; no input photos."""
from pathlib import Path
import sys, json, subprocess, os, hashlib, importlib.util
import numpy as np
from PIL import Image
r=Path(__file__).resolve().parents[3]; sys.path.insert(0,str(r))
from ota import visao3d as B
import types
baseline_file=r/'ota/visao3d_original.py'
source=baseline_file.read_bytes() if baseline_file.exists() else subprocess.check_output(['git','-C',str(r),'show','55d09ce06ac8b84c5ff1eaeee28d326f32bd8bb6:ota/visao3d.py'])
A=types.ModuleType('ota_baseline');exec(compile(source,'ota-baseline-pin.py','exec'),A.__dict__)
D=Path(__file__).parent
def fixture(f,i):
    y,x=np.indices((80,96)); dx=i%3-1;dy=(i*2)%5-2
    x=x-dx; y=y-dy
    rect=lambda a,b,c,d:(x>=a)&(x<c)&(y>=b)&(y<d)
    m=(rect(30,20,65,30)|rect(43,30,52,60)) if f==0 else ((rect(26,37,65,56)|rect(36,28,65,37)|rect(50,19,65,28)) if f==1 else (rect(27,21,69,60)&~rect(38,32,55,46)))
    rng=np.random.default_rng(1729+f*60+i)
    rgb=np.repeat(np.where(m,210 if i%2==0 else 30,35 if i%2==0 else 216)[:,:,None],3,axis=2).astype(int)
    rgb+=rng.integers(-3,4,size=rgb.shape)
    return rgb.astype(np.uint8),m
roi=(14,10,68,59)
def iou(a,b): return float((a&b).sum()/(a|b).sum())
def same(a,b):return np.array_equal(a['foreground'],b['foreground']) and np.array_equal(a['layers'],b['layers']) and {k:v for k,v in a.items() if k not in ('layers','foreground')}=={k:v for k,v in b.items() if k not in ('layers','foreground')}
rows=[]
for f in range(3):
    for i in range(6):
        rgb,m=fixture(f,i)
        A.cv2.setRNGSeed(81);a=A.analyze(rgb,roi=roi)
        B.cv2.setRNGSeed(81);base=B.analyze(rgb,roi=roi);assert same(a,base)
        b=B.analyze(rgb,roi=roi,motriz_contour=True,synthetic=True)
        assert not b['layers'].any() and all(q['distance_m'] is None for q in b['regions'])
        rows.append({'family':f,'index':i,'split':'holdout' if i>=2 else 'calibration','baseline_iou':iou(a['foreground'],m),'cpu_iou':iou(b['foreground'],m),'state':b['review_state'],'default_equal':True,'truth_area':int(m.sum()),'cpu_area':int(b['foreground'].sum())})
# Further default branches (no metric claim in CPU).
rgb,m=fixture(1,5)
for args in ({'near_score':np.ones(m.shape)},{'near_score':np.where(m,3.,1.)},{'metric_depth':np.where(m,2.,4.),'focal_px':90}):
    assert same(A.analyze(rgb,**args),B.analyze(rgb,**args))
# Genuine process without cv2: block imports, not a monkeypatch of its operations.
sample=D/'input.png'; Image.fromarray(rgb).save(sample)
probe=r"""import sys,importlib.abc,runpy
class NoCV(importlib.abc.MetaPathFinder):
 def find_spec(self,fullname,path=None,target=None):
  if fullname=='cv2' or fullname.startswith('cv2.'):raise ImportError('cv2 deliberately unavailable')
sys.meta_path.insert(0,NoCV())
sys.path.insert(0,sys.argv.pop(1));sys.path.insert(0,sys.argv.pop(1))
sys.argv=['ota.visao3d',*sys.argv[1:]]
runpy.run_module('ota.visao3d',run_name='__main__')
"""
dep=str(Path(np.__file__).resolve().parent.parent)
cmd=[sys.executable,'-B','-I','-c',probe,str(r),dep,str(sample),'--roi-only','--roi',*map(str,roi),'--out',str(D/'cli')]
failed=subprocess.run(cmd,capture_output=True,text=True)
good=subprocess.run(cmd+['--motriz-contour','--synthetic'],capture_output=True,text=True)
assert failed.returncode!=0 and 'OpenCV unavailable' in failed.stderr and good.returncode==0,good.stderr
mask=np.array(Image.open(D/'cli/figura.png'))>0
api=B.analyze(rgb,roi=roi,motriz_contour=True,synthetic=True);assert np.array_equal(mask,api['foreground'])
# Also run the entire holdout with cv2 disabled at module boundary.
old=B.cv2;B.cv2=None
for f in range(3):
 for i in range(2,6):
    a,m=fixture(f,i); c=B.analyze(a,roi=roi,motriz_contour=True,synthetic=True); assert iou(c['foreground'],m)>=.98
B.cv2=old
guards={}
def guard(name,a,q=roi,**kw):
 try:
    out=B.analyze(a,roi=q,motriz_contour=True,**kw);guards[name]=out.get('reason','NOT_REJECTED')
 except ValueError as ex:guards[name]=str(ex)
guard('origin',rgb,synthetic=False);guard('depth',rgb,synthetic=True,near_score=np.ones(m.shape));guard('uniform',np.full_like(rgb,128),synthetic=True)
guard('low_contrast',np.where(m[:,:,None],104,100).repeat(3,axis=2).astype(np.uint8),synthetic=True)
guard('clipped_roi',rgb,(40,30,20,20),synthetic=True)
a=np.zeros_like(rgb);a[20:32,25:37]=220;a[32:44,37:49]=220;guard('corner_topology',a,synthetic=True)
a=np.zeros_like(rgb);a[20:32,25:37]=220;a[45:57,55:67]=220;guard('two_subjects',a,synthetic=True)
assert all(v!='NOT_REJECTED' for v in guards.values()),guards
h=[v for v in rows if v['split']=='holdout']
acc={'baseline_mean':float(np.mean([v['baseline_iou'] for v in h])),'cpu_mean':float(np.mean([v['cpu_iou'] for v in h])),'cpu_iou_ge_098':sum(v['cpu_iou']>=.98 for v in h)}
assert acc['cpu_iou_ge_098']>=11 and acc['cpu_mean']>=acc['baseline_mean']-.02,acc
receipt={'rows':rows,'holdout':acc,'guards':guards,'default_roi_parity':18,'default_depth_regressions':3,'cli_no_cv2_baseline_exit':failed.returncode,'cli_no_cv2_candidate_exit':good.returncode,'cli_api_parity':True,'holdout_without_cv2':12,'scope':'only generated 2D shapes','original_sha256':hashlib.sha256(source).hexdigest(),'motor_sha256':hashlib.sha256((r/'ota/motriz_contour/motor.py').read_bytes()).hexdigest()}
(D/'receipt.json').write_text(json.dumps(receipt,indent=2),encoding='utf8')
print(json.dumps({k:v for k,v in receipt.items() if k!='rows'},indent=2))
