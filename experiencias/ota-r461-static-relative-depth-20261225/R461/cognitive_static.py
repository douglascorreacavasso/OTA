"""R461: explicitly restricted synthetic static indoor geometry, relative depth only."""
import os,sys,pathlib,json,hashlib,math,sqlite3,time,importlib.util
D=pathlib.Path(__file__).resolve().parent;F=D/'factory-sources'
M=pathlib.Path(os.environ.get('OTA_QA_MODEL_DIR',r'E:\VOTRA-STATIC-DEPTH-PROBE-20261225\model'))
DEPS=pathlib.Path(os.environ.get('OTA_QA_DEPS_DIR',r'E:\VOTRA-STATIC-DEPTH-PROBE-20261225\deps'))
sys.path.insert(0,str(DEPS))
os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',CUDA_VISIBLE_DEVICES='-1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
import numpy as np, torch, cv2, transformers
from PIL import Image,ImageDraw
from transformers import AutoConfig,AutoModelForDepthEstimation,AutoImageProcessor
import visao3d as native
torch.set_num_threads(2);torch.set_num_interop_threads(1);assert not torch.cuda.is_available()
SOURCE='d11ef5f48809f786858db5e317e92ba3dec92a1b';CONTRACT='2719b5ec994a81a503c03db02a23886ee58e9b0f';PREREG='2dd73fa0e5cb0dfd5931791416d2b9dfab9e74cd1271f08bb9c94a6255b4f365'
MODEL_ID='depth-anything/Depth-Anything-V2-Small-hf';REV='5426e4f0f36572d16453bbda7a8389317b1bef99'
PIN={'model.safetensors':'3152477ce0d8d6978d76b995120de97cb5b928701fd0f817769f59e249a16b70','config.json':'c56698d3643dde1f83ea2212759e6b31a22b8f827246a36dd007ee8a22b3ff75','preprocessor_config.json':'d41175c0d889477ca8fc67191e540faef14baf6275157b3fdecf78469e6bbf84'}
def canon(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
def digest(x):return hashlib.sha256(canon(x).encode()).hexdigest()
def sha(p):
 with pathlib.Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def blob(p):
 b=pathlib.Path(p).read_bytes();return hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text(encoding='utf-8-sig'))
MODEL=digest([MODEL_ID,REV,PIN]); PARAM={'device':'cpu','threads':2,'depth_type':'relative','transformers':transformers.__version__,'torch':torch.__version__,'cv2':cv2.__version__,'numpy':np.__version__}
def verify():
 return blob(D/'visao3d.py')==SOURCE and blob(D/'PORTABLE-CONTRACT.json')==CONTRACT and sha(D/'PREREG.json')==PREREG and all((M/k).is_file() and sha(M/k)==v for k,v in PIN.items())
assert native.MonocularDepth.__init__.__defaults__[0]==MODEL_ID and AutoConfig.from_pretrained(str(M),local_files_only=True).depth_estimation_type=='relative'
P=read(D/'PREREG.json');SPECS={x['id']:x for x in P['fixtures']}
# All input images are generated exactly from frozen fixture specifications. No file import surface.
def render(f):
 im=Image.new('RGB',(320,240),f['wall']);dr=ImageDraw.Draw(im)
 dr.rectangle((0,111,319,239),fill=f['table']);dr.line((0,111,319,111),fill='#7b7369',width=2)
 x,y,w,h=(f[k] for k in ('x','y','w','h'))
 if f['kind']=='cylinder':
  dr.ellipse((x-8,y+h-8,x+w+15,y+h+15),fill='#776d64')
  dr.rectangle((x,y,x+w,y+h-10),fill=f['face'])
  dr.ellipse((x,y+h-18,x+w,y+h+2),fill=f['side'])
  dr.rectangle((x,y+7,x+w,y+h-14),fill=f['face'])
  dr.ellipse((x,y-13,x+w,y+12),fill=f['top'])
  dr.ellipse((x+6,y-9,x+w-6,y+8),outline=f['side'],width=2)
 else:
  dr.polygon([(x,y+h),(x+w,y+h),(x+w+30,y+h+8),(x+20,y+h+13)],fill='#776b60')
  levels=3;level=h//levels
  for i in reversed(range(levels)):
   yy=y+i*level; xx=x+(2 if i==1 else 0); ww=w-(4 if i==1 else 0)
   dr.polygon([(xx,yy),(xx+ww,yy),(xx+ww+19,yy-12),(xx+19,yy-12)],fill=f['top'])
   dr.rectangle((xx,yy,xx+ww,yy+level-1),fill=f['face'])
   dr.polygon([(xx+ww,yy),(xx+ww+19,yy-12),(xx+ww+19,yy+level-13),(xx+ww,yy+level-1)],fill=f['side'])
 return im
def fixture_path(fid):
 if fid not in SPECS:raise ValueError('unregistered synthetic fixture')
 p=D/'fixtures'/(fid+'.png');assert p.resolve().is_relative_to((D/'fixtures').resolve());return p
def fixture_metadata(fid):
 f=dict(SPECS[fid]);p=fixture_path(fid);im=render(f)
 with Image.open(p) as opened:actual=np.asarray(opened.convert('RGB'))
 native.rgb_check(actual);assert actual.shape==(240,320,3) and np.array_equal(actual,np.asarray(im))
 x,y,w,h=(f[k] for k in ('x','y','w','h'))
 return {'id':fid,'part':f['part'],'sha256':sha(p),'shape':[240,320,3],'face':[x+9,y+14,x+w-9,y+h-15],'wall':[212,20,280,64]}
def artifact_sha(arr):return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
def oracle(arr,f):
 shape=list(arr.shape)==[240,320];finite=bool(np.isfinite(arr).all());valid=shape and finite and str(arr.dtype)=='float32'
 if not valid:return {'shape':shape,'finite':finite,'dtype':str(arr.dtype),'valid_fraction':float(np.isfinite(arr).mean()),'verified':False}
 x0,y0,x1,y1=f['face'];u0,v0,u1,v1=f['wall']
 box=float(np.median(arr[y0:y1,x0:x1]));wall=float(np.median(arr[v0:v1,u0:u1]));spread=float(np.ptp(arr));order=box>wall
 return {'shape':shape,'finite':finite,'dtype':str(arr.dtype),'valid_fraction':1.0,'nonconstant':spread>1e-6,'synthetic_ordering':order,'verified':bool(spread>1e-6 and order)}
MODEL_CALLS=[];MODEL_LOADS=[];BLOCKED=[];_SESSION=None
def audit(event,args):
 if event.startswith('socket.') or event in ('subprocess.Popen','os.system'):
  BLOCKED.append(event);raise PermissionError('offline static synthetic QA')
sys.addaudithook(audit)
def session():
 global _SESSION
 if _SESSION is None:
  t=time.perf_counter();m=native.MonocularDepth(model=str(M),download=False,device='cpu')
  assert m.model.config.depth_estimation_type=='relative' and str(next(m.model.parameters()).device)=='cpu'
  MODEL_LOADS.append({'seconds':time.perf_counter()-t,'class':type(m.model).__name__,'device':'cpu','relative':True})
  def observe(*_):MODEL_CALLS.append({'class':type(m.model).__name__,'device':'cpu','relative':True})
  m._qa_hook=m.model.register_forward_hook(observe);_SESSION=m
 return _SESSION
def reset_session():
 global _SESSION
 if _SESSION is not None:_SESSION._qa_hook.remove();_SESSION=None
def run_native(f):
 assert f==fixture_metadata(f['id'])
 with Image.open(fixture_path(f['id'])) as im:rgb=np.asarray(im.convert('RGB'))
 native.rgb_check(rgb);before=len(MODEL_CALLS);arr=session().predict(rgb)
 assert len(MODEL_CALLS)==before+1
 return arr,{'array_sha':artifact_sha(arr),'quality':oracle(arr,f),'trace':['rgb_check','predict']}
def load_factory(name,rel,aliases=None):
 old={k:sys.modules.get(k) for k in (aliases or {})}
 try:
  sys.modules.update(aliases or {})
  spec=importlib.util.spec_from_file_location('ota_static_'+name,F/rel);m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);return m
 finally:
  for k,v in old.items():
   if v is None:sys.modules.pop(k,None)
   else:sys.modules[k]=v
class Factory:
 def __init__(self,db):
  self.pins=read(F/'manifest.json');self.revision=digest(self.pins);self.db=db
  for f in self.pins:
   p=(F/f['dest']).resolve();assert p.is_relative_to(F.resolve()) and sha(p)==f['sha256'] and blob(p)==f['blob']
  mrc=load_factory('mrc','receita/mrc.py');fab=load_factory('fab','receita/fabrica.py',{'mrc':mrc})
  self.v31=load_factory('v31','receita/receitas_v31.py',{'fabrica':fab});self.v32=load_factory('v32','receita/receitas_v32.py',{'fabrica':fab,'receitas_v31':self.v31})
  self.formula=load_factory('formula','formula/engine.py');self.rules=load_factory('rules','regras/mre.py');self.meta=load_factory('meta','meta/evolucao.py');self.meta.setup(db);self.form=self.formula.compile_expr('width*height',['width','height'])
 def stage(self,f,fn,r):return {'factory':f,'operation':fn,'result':r,'revision':self.revision}
 def policy(self,facts,action):
  R=self.rules;req=tuple((k,True) for k in sorted(facts));rule=R.Regra('ota-static-'+action,(req,),f'permitir:{action}',1,'validado');m=R.MotorRegras();m.autorizar(rule)
  obs=[R.Observacao(k,v,'typed-synthetic-only') for k,xs in facts.items() for v in xs]
  dec=m.decidir([rule],obs,action); vals={k:R.valor_fato(obs,k).value for k in facts}
  return {'decision':dec,'facts':vals,'approved':dec=='permitido' and all(v=='verdadeiro' for v in vals.values()),'ruleSha':rule.assinatura()}
 def plan(self,r,f):
  steps=[{'id':'rgb_check','deps':[],'kind':'rgb_check'},{'id':'predict','deps':['rgb_check'],'kind':'relative_depth'}]
  key=digest([self.revision,SOURCE,MODEL,CONTRACT,PARAM,r,steps]);chosen=self.meta.choose_recipe(limited=True);sel=chosen['escolhida'];ok=self.meta.validate(sel['passos']);assert ok[0]
  stages=[self.stage('metacognition','choose_recipe+validate',{'selected':sel,'valid':list(ok),'scope':chosen['escopo']})];per={}
  for s in steps:
   rule=self.policy({'source':[True],'model':[True],'fixture':[True],'static_only':[True],'relative_only':[True]},'admit');assert rule['approved']
   if s['id']=='predict':
    h,w,_=f['shape'];v=self.form([[w,h]]);m=self.formula.metrics(v,np.array([w*h]),atol=0,rtol=0)
    form={'expr':'width*height','actual':float(v[0]),'expected':w*h,'metrics':m,'approved':m['acerto']==1 and m['invalidos']==0};assert form['approved']
   else:form={'skipped':True,'reason':'native RGB validation no scalar formula'}
   per[s['id']]=[self.stage('rules','MotorRegras.decidir+valor_fato',rule),self.stage('formulas','skip' if form.get('skipped') else 'compile_expr+metrics',form)]
  g=self.v32.grafo_receita({'nos':[s['id'] for s in steps],'arestas':[[a,s['id']] for s in steps for a in s['deps']]})
  stages.append(self.stage('recipes','grafo_receita',g))
  return {'key':key,'revision':self.revision,'stages':stages,'perStep':per,'order':g['ordem'],'steps':steps}
 def final(self,p,result):
  con=self.v31.conformidade({'variantes':[p['order']],'observado':result['trace']})
  pol=self.policy({'native_verified':[result['quality']['verified']],'trace':[con['conforme']],'source_current':[True],'offline':[not BLOCKED]},'graph_evidence')
  met=self.meta.validate(p['stages'][0]['result']['selected']['passos'])
  return {'revision':self.revision,'preflightKey':p['key'],'approved':bool(pol['approved'] and met[0] and p['revision']==self.revision),'resultDigest':digest(result),'stages':[self.stage('recipes','conformidade',con),self.stage('rules','MotorRegras.decidir',pol),self.stage('metacognition','validate',list(met))]}
class Adapter:
 def __init__(self,path,manifest):
  self.fixtures={f['id']:f for f in manifest};assert set(self.fixtures)==set(SPECS)
  self.db=sqlite3.connect(path)
  self.db.executescript("PRAGMA journal_mode=WAL;PRAGMA synchronous=FULL;CREATE TABLE IF NOT EXISTS plans(key TEXT PRIMARY KEY,route TEXT UNIQUE,body TEXT,sha TEXT);CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY AUTOINCREMENT,state TEXT,key TEXT);CREATE TABLE IF NOT EXISTS receipts(id INTEGER PRIMARY KEY,key TEXT,category TEXT,body TEXT,sha TEXT);CREATE TABLE IF NOT EXISTS graph(key TEXT PRIMARY KEY,x REAL,y REAL,z REAL,weight REAL,receipt INTEGER);CREATE TABLE IF NOT EXISTS cache(route TEXT PRIMARY KEY,receipt INTEGER,array_sha TEXT);CREATE TABLE IF NOT EXISTS audit(key TEXT PRIMARY KEY,body TEXT);CREATE TABLE IF NOT EXISTS edges(src TEXT,dst TEXT,kind TEXT,PRIMARY KEY(src,dst,kind));")
  self.factory=Factory(self.db);self.db.execute("UPDATE jobs SET state='interrupted' WHERE state='queued'");self.db.commit()
 def req(self,f):return {'fixture':f['id'],'part':f['part'],'input_sha':f['sha256'],'goal':'static_relative_depth','source':SOURCE,'model':MODEL,'contract':CONTRACT,'param':PARAM}
 def route(self,r):return digest([self.factory.revision,SOURCE,MODEL,CONTRACT,PARAM,r])
 def admission(self,r):
  if type(r)!=dict or type(r.get('fixture')) is not str:return None
  f=self.fixtures.get(r['fixture'])
  if not f or r!=self.req(f) or not verify():return None
  try:return f if f==fixture_metadata(f['id']) else None
  except (OSError,ValueError,AssertionError):return None
 def reject(self,why,r):
  pol=self.factory.policy({'typed':[False],'static_only':[True]},'reject');assert not pol['approved'];key=digest([why,repr(r)])
  self.db.execute('INSERT OR IGNORE INTO audit VALUES(?,?)',(key,canon({'reason':why,'rule':pol})));self.db.commit();return {'ok':False,'reason':why,'native_calls':0}
 def file(self,k):
  assert len(k)==64 and all(c in '0123456789abcdef' for c in k);p=D/'artifacts'/(k+'.npy');assert p.resolve().is_relative_to((D/'artifacts').resolve());return p
 def run(self,r,mode='fresh'):
  f=self.admission(r)
  if not f or mode not in ('fresh','exact_cache'):return self.reject('typed_or_pin',r)
  route=self.route(r);row=self.db.execute('SELECT key,body,sha FROM plans WHERE route=?',(route,)).fetchone();hit=bool(row)
  if hit:
   p=json.loads(row[1])
   if digest(p)!=row[2] or p['key']!=row[0] or p['key']!=digest([self.factory.revision,SOURCE,MODEL,CONTRACT,PARAM,r,p['steps']]):return self.reject('tampered_plan',r)
  else:
   if mode=='exact_cache':return self.reject('no_exact_cache',r)
   p=self.factory.plan(r,f);self.db.execute('INSERT INTO plans VALUES(?,?,?,?)',(p['key'],route,canon(p),digest(p)));self.db.commit()
  if mode=='exact_cache':
   if f['part']!='train':return self.reject('holdout_not_cache',r)
   rec=self.db.execute('SELECT c.receipt,c.array_sha,r.body,r.sha FROM cache c JOIN receipts r ON c.receipt=r.id WHERE c.route=? AND r.category=? AND r.key=?',(route,'positive',p['key'])).fetchone()
   if not rec:return self.reject('no_exact_cache',r)
   body=json.loads(rec[2]);result=body['result']
   if digest(body)!=rec[3] or result['array_sha']!=rec[1] or body['final']['resultDigest']!=digest(result) or not body['final']['approved']:return self.reject('tampered_cache',r)
   try:arr=np.load(self.file(rec[1]),allow_pickle=False)
   except (ValueError,OSError,AssertionError):return self.reject('invalid_artifact',r)
   if artifact_sha(arr)!=rec[1] or oracle(arr,f)!=result['quality']:return self.reject('tampered_artifact',r)
   return {'ok':True,'result':result,'native_calls':0,'cache':True,'plan_hit':True,'receipt_id':rec[0]},arr
  jid=self.db.execute("INSERT INTO jobs(state,key) VALUES('queued',?)",(p['key'],)).lastrowid;self.db.commit()
  before=len(MODEL_CALLS);arr,result=run_native(f);final=self.factory.final(p,result);cat='holdout' if f['part']=='holdout' else ('positive' if final['approved'] else 'negative')
  body={'key':p['key'],'result':result,'final':final,'category':cat,'native_calls':len(MODEL_CALLS)-before}
  self.db.execute('INSERT INTO receipts VALUES(?,?,?,?,?)',(jid,p['key'],cat,canon(body),digest(body)));self.db.execute('UPDATE jobs SET state=? WHERE id=?',('verified' if final['approved'] else 'failed',jid))
  if cat=='positive':
   k=digest([p['key'],result['array_sha']]);q=result['quality'];coords=(float(arr.shape[0]*arr.shape[1]),q['valid_fraction'],float(q['synthetic_ordering']))
   added=self.db.execute('INSERT OR IGNORE INTO graph VALUES(?,?,?,?,?,?)',(k,*coords,1.,jid)).rowcount
   if added:
    for (other,) in self.db.execute('SELECT key FROM graph WHERE key<>? AND y=?',(k,coords[1])).fetchall():self.db.execute('INSERT OR IGNORE INTO edges VALUES(?,?,?)',(other,k,'same_validity'))
    support=self.db.execute('SELECT count(*) FROM graph WHERE y=? AND z=?',(coords[1],coords[2])).fetchone()[0];self.db.execute('UPDATE graph SET weight=? WHERE y=? AND z=?',(float(support),coords[1],coords[2]))
    self.factory.meta.assertion(self.db,k,'native_static_depth_receipt',True,time.time(),None,final['resultDigest'])
   path=self.file(result['array_sha'])
   if not path.exists():
    with path.open('xb') as file:np.save(file,arr,allow_pickle=False);file.flush();os.fsync(file.fileno())
   assert artifact_sha(np.load(path,allow_pickle=False))==result['array_sha']
   self.db.execute('INSERT OR IGNORE INTO cache VALUES(?,?,?)',(route,jid,result['array_sha']))
  elif cat=='negative':self.factory.meta.reflect(self.db,'receita','ota-static-r461',{'reason':'oracle_failed','receipt':jid})
  self.db.commit()
  return {'ok':final['approved'],'result':result,'native_calls':len(MODEL_CALLS)-before,'cache':False,'plan_hit':hit,'receipt_id':jid,'final':final},arr
 def status(self):
  return {'plans':self.db.execute('SELECT count(*) FROM plans').fetchone()[0],'graph':self.db.execute('SELECT count(*) FROM graph').fetchone()[0],'edges':self.db.execute('SELECT count(*) FROM edges').fetchone()[0],'receipts':dict(self.db.execute('SELECT category,count(*) FROM receipts GROUP BY category')),'cache':self.db.execute('SELECT count(*) FROM cache').fetchone()[0],'interrupted':self.db.execute("SELECT count(*) FROM jobs WHERE state='interrupted'").fetchone()[0]}
 def shortlist(self,x,y,z):
  rows=self.db.execute('SELECT key,x,y,z,weight FROM graph').fetchall()
  return sorted([{'key':k,'score':w/(1+math.sqrt(((x-a)/76800)**2+(y-b)**2+(z-c)**2))} for k,a,b,c,w in rows],key=lambda r:(-r['score'],r['key']))[:5]
 def close(self):self.db.close()
