"""Train/evaluate from deterministic synthetic scenes; no physical-camera claim."""
import argparse,json,sys,time
from pathlib import Path
import cv2
import numpy as np
from ota.qualidade_neural import FEATURES, SCHEMA, features, score
from ota.qualidade3d import assess

SPLITS={'train':range(100,148),'validation':range(200,216),'test':range(300,324)}

def scene(seed):
    r=np.random.default_rng(seed)
    yy,xx=np.indices((64,80),dtype=np.float32)
    phase=r.uniform(0,6.28); f=r.uniform(.04,.12)
    gt=(r.uniform(1.4,3.8)+r.uniform(-.003,.003)*xx+r.uniform(-.003,.003)*yy
        +r.uniform(.02,.07)*np.sin(xx*f+phase)).astype(np.float32)
    # Scene layout and photometry are generated per ID, never shared across splits.
    for _ in range(int(r.integers(1,4))):
        cx,cy,rx,ry=r.uniform(15,65),r.uniform(12,52),r.uniform(6,19),r.uniform(6,16)
        gt[((xx-cx)/rx)**2+((yy-cy)/ry)**2<1]-=r.uniform(.2,.65)
    light=135+36*np.cos(xx*.09+phase)+20*np.sin(yy*.11); tex=6+24*(np.sin(xx*.035+phase)**2)
    gray=light+r.normal(0,1,gt.shape)*tex
    rgb=np.clip(np.stack([gray+r.uniform(-20,20) for _ in range(3)],2),0,255).astype(np.uint8)
    obs=gt*(1+r.normal(0,r.uniform(.002,.008),gt.shape)).astype(np.float32)
    # Independent reference supports explicit bad label: > max(3cm, 4%).
    # Smooth corruptions evade the native 3x3 discontinuity rule.
    for _ in range(5):
        cx,cy=r.uniform(7,73),r.uniform(7,56)
        rx,ry=r.uniform(4,13),r.uniform(3,11)
        space=((xx-cx)/rx)**2+((yy-cy)/ry)**2
        m=space<1
        amp=r.uniform(.04,.125)*(1 if r.random()>.5 else -1)
        if r.random()<.65:rgb[m]=np.clip(rgb[m]*.3+np.mean(rgb[m])*.7,0,255).astype(np.uint8)
        obs+=np.where(m,gt*amp*np.sqrt(np.maximum(1-space,0)),0).astype(np.float32)
    bad=r.random(gt.shape)<.01
    obs[bad]*=1+r.uniform(-.2,.2,bad.sum())
    obs[r.random(gt.shape)<.006]=np.nan
    y=np.abs(obs-gt)>np.maximum(.03,.04*gt)
    base=assess(rgb,obs)['usable']
    return rgb,obs,gt,y,base

def collect(ids):
    rows=[]
    for s in ids:
        rgb,z,gt,y,base=scene(s)
        rows.append((s,features(rgb,z)[base],y[base],int(base.sum()),int(base.size)))
    return rows

def fit(x,y):
    r=np.random.default_rng(1517);x=x.astype(np.float32)
    m={'mean':x.mean(0),'std':np.maximum(x.std(0),1e-4)}
    x=np.clip((x-m['mean'])/m['std'],-12,12)
    w=r.normal(0,.28,(8,12)).astype(np.float32);a=np.zeros(12,np.float32)
    v=r.normal(0,.28,12).astype(np.float32);b=np.float32(0)
    pos=np.flatnonzero(y);neg=np.flatnonzero(~y)
    for i in range(2400):
        ind=np.r_[r.choice(pos,256),r.choice(neg,256)];X=x[ind]; Y=y[ind]
        pre=X@w+a;hidden=np.maximum(0,pre)
        z=np.clip(hidden@v+b,-35,35);d=(1/(1+np.exp(-z))-Y)/len(ind)
        h=d[:,None]*v*(pre>0);lr=.045/(1+i/1800)
        v-=lr*(hidden.T@d+.0005*v);b-=lr*d.sum()
        w-=lr*(X.T@h+.0005*w);a-=lr*h.sum(0)
    return dict(m,w1=w,b1=a,w2=v,b2=b)

def metrics(p,y):
    tp=int((p&y).sum());fp=int((p&~y).sum());fn=int((~p&y).sum());tn=int((~p&~y).sum())
    return dict(tp=tp,fp=fp,fn=fn,tn=tn,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),
                f1=2*tp/max(1,2*tp+fp+fn),flag_fraction=(tp+fp)/len(p))
def pick(s,y):
    # Select max recall at >= 50% precision on validation only. Same target for residual baselines.
    ps=[]
    for t in np.unique(np.quantile(s,np.linspace(.05,.999,128))):
        d=metrics(s>=t,y)
        if d['precision']>=.50 and d['tp']:ps.append((d['recall'],d['precision'],float(t)))
    return max(ps,default=(0.,0.,float(np.nextafter(float(s.max()),np.inf))))[2]

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    sets={k:collect(v) for k,v in SPLITS.items()}
    join=lambda k:(np.concatenate([j[1] for j in sets[k]]),np.concatenate([j[2] for j in sets[k]]))
    x,y=join('train');m=fit(x,y)
    vx,vy=join('validation');tx,ty=join('test')
    methods={'neural':(score(vx,m),score(tx,m)),'residual_5':(vx[:,3],tx[:,3]),'local_spread_11':(vx[:,5],tx[:,5])}
    results={};thresholds={}
    for key,(s,t) in methods.items():
        h=pick(s,vy);thresholds[key]=h
        results[key]=dict(threshold=h,validation=metrics(s>=h,vy),test=metrics(t>=h,ty))
    results['native_only']={'test':metrics(np.zeros_like(ty),ty)}
    model={k:np.asarray(v).tolist() for k,v in m.items()}|{'schema':SCHEMA,'features':list(FEATURES),'threshold':thresholds['neural']}
    report={'dataset':'synthetic only','splits':{k:list(v) for k,v in SPLITS.items()},'test_native_usable':int(len(ty)),
    'test_bad_among_native_usable':int(ty.sum()),'per_scene':[{'id':s,**metrics(score(X,m)>=model['threshold'],Y)} for s,X,Y,_,_ in sets['test']],
    'baseline_definition':'Alerts among positions accepted by native rule; compares validation-selected operating points and no additional alerts.',
    'label':'abs(observed_m-reference_m)>max(0.03m,0.04*reference_m); reference only used to label.',
    'results':results,'numpy':np.__version__,'opencv':cv2.__version__}
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'qualidade_neural_v1.json').write_text(json.dumps(model,indent=2)+'\n')
    (a.out/'resultado.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':main()
