"""OTA native MonocularDepth: only 2 invented static indoor geometric illustrations."""
import os,sys,pathlib,hashlib,json,time
D=pathlib.Path(__file__).resolve().parent
M=pathlib.Path(r'E:\VOTRA-STATIC-DEPTH-PROBE-20261225\model')
sys.path.insert(0,r'E:\VOTRA-STATIC-DEPTH-PROBE-20261225\deps')
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np,torch,cv2,transformers
from PIL import Image,ImageDraw
import visao3d as native
torch.set_num_threads(2);torch.set_num_interop_threads(1);assert not torch.cuda.is_available()
PIN={'model.safetensors':'3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70','config.json':'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75','preprocessor_config.json':'d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84'}
SOURCE='d11ef5f48809f786858db5e317e92ba3dec92a1b'
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(p):
 b=p.read_bytes();return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
assert native.MonocularDepth.__init__.__defaults__[0]=='depth-anything/Depth-Anything-V2-Small-hf' and blob(D/'visao3d.py')==SOURCE
assert all(sha(M/k)==v for k,v in PIN.items())
fixtures=[{'id':'cylinder','kind':'cylinder','face':[84,147,142,204],'wall':[210,25,280,75]},{'id':'books','kind':'stack of geometric rectangular volumes','face':[154,166,212,198],'wall':[20,25,90,75]}]
prereg={'schema':'ota-static-relative-depth-probe/1','scope':'two invented static indoor geometric illustrations; no person, camera, identification, tracking, robot, actuator, weapon, metric','fixtures':fixtures,'gates':'one real model load, two forward calls, finite shape float32 nonconstant, predeclared front object > wall relative median, negative malformed input no extra forward, no network, source/weights unchanged','model_revision':'5426e4f0f36572d16453bbda7a8389317b1bef99','model_files':PIN}
(D/'PREREG.json').write_text(json.dumps(prereg,indent=2),encoding='utf-8')
def draw(f):
 if f['id']=='cylinder':
  im=Image.new('RGB',(320,240),'#e3dcce');p=ImageDraw.Draw(im)
  p.rectangle((0,113,319,239),fill='#987a63');p.line((0,113,319,113),fill='#7b6e59',width=3)
  p.ellipse((72,200,170,221),fill='#706355')
  p.rectangle((66,133,158,201),fill='#607d92');p.ellipse((66,189,158,215),fill='#526b7e');p.rectangle((66,138,158,194),fill='#628499')
  p.ellipse((66,119,158,146),fill='#9cb9c7');p.ellipse((72,123,152,143),outline='#4d6779',width=2)
 else:
  im=Image.new('RGB',(320,240),'#cfdad2');p=ImageDraw.Draw(im)
  p.rectangle((0,112,319,239),fill='#bcaa8b');p.line((0,112,319,112),fill='#93846b',width=2)
  p.polygon([(118,206),(225,206),(263,210),(148,222)],fill='#8b7c64')
  for y,h,c,s,t in [(184,23,'#52668c','#35445f','#8897b9'),(161,22,'#98665b','#6f4945','#bf9783'),(140,21,'#a49d58','#777540','#c8c38c')]:
   p.polygon([(120,y),(228,y),(250,y-15),(142,y-15)],fill=t);p.rectangle((120,y,228,y+h),fill=c);p.polygon([(228,y),(250,y-15),(250,y+h-15),(228,y+h)],fill=s)
 return im
blocked=[]
def audit(event,args):
 if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
  blocked.append(event);raise PermissionError('offline static synthetic QA')
sys.addaudithook(audit)
t=time.perf_counter();engine=native.MonocularDepth(model=str(M),download=False,device='cpu');load=time.perf_counter()-t
assert engine.model.config.depth_estimation_type=='relative' and str(next(engine.model.parameters()).device)=='cpu'
count=[0];handle=engine.model.register_forward_hook(lambda *a: count.__setitem__(0,count[0]+1))
records=[]
for f in fixtures:
 im=draw(f);p=D/(f['id']+'.png');im.save(p);rgb=np.asarray(im);t=time.perf_counter();arr=engine.predict(rgb);elapsed=time.perf_counter()-t
 x,y,X,Y=f['face'];u,v,U,V=f['wall'];valid=bool(np.isfinite(arr).all())
 shape=arr.shape==(240,320) and str(arr.dtype)=='float32';order=float(np.median(arr[y:Y,x:X]))>float(np.median(arr[v:V,u:U]))
 records.append({'id':f['id'],'fixture_sha':sha(p),'result_sha':hashlib.sha256(arr.tobytes()).hexdigest(),'shape':list(arr.shape),'finite':valid,'dtype':str(arr.dtype),'nonconstant':bool(np.ptp(arr)>1e-6),'order':order,'quality':bool(valid and shape and np.ptp(arr)>1e-6 and order),'elapsed_s':elapsed})
before=count[0];neg={}
for k,bad in [('float',np.zeros((20,20,3),np.float32)),('gray',np.zeros((20,20),np.uint8)),('tiny',np.zeros((8,8,3),np.uint8))]:
 try:engine.predict(bad);neg[k]=False
 except ValueError:neg[k]=True
handle.remove()
gates={'real_model':type(engine.model).__name__=='DepthAnythingForDepthEstimation' and engine.model.config.depth_estimation_type=='relative','cpu':str(next(engine.model.parameters()).device)=='cpu','forward_2':count[0]==before==2,'quality':all(x['quality'] for x in records),'negative':all(neg.values()),'offline':not blocked,'exact_pins':all(sha(M/k)==v for k,v in PIN.items()) and blob(D/'visao3d.py')==SOURCE}
proof={'gates':gates,'passed':all(gates.values()),'source_blob':SOURCE,'source_sha':sha(D/'visao3d.py'),'model_revision':prereg['model_revision'],'model_files':PIN,'prereg_sha':sha(D/'PREREG.json'),'model_load_s':load,'forwards':count[0],'records':records,'negative':neg,'offline_attempts':blocked,'runtime':{'torch':torch.__version__,'transformers':transformers.__version__,'cv2':cv2.__version__},'stable_changed':False,'training':False,'downloaded':False,'metric_depth':False}
p=D/'PROOF.json';p.write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof));print('proof SHA',sha(p));assert proof['passed']
