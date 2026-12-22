"""Aviso experimental sobre GrabCut em objetos cotidianos, não detector nem identidade."""
import json
from pathlib import Path
import numpy as np
import cv2
from .core import box_checked, grabcut, metrics, rgb
from .hierarchy import containment
from .core import Region

VERSAO="iris-qualidade-grabcut/1"
NOMES=("acordo_caixa_expandida","fracao_caixa","maior_componente","separacao_cor","suporte_borda","fragmentos","vazamento_caixa")

def sinais(im,box,r,positive=(),negative=()):
    a=rgb(im);h,w=a.shape[:2];x0,y0,x1,y1=box_checked(a,box)
    if h*w>500_000:raise ValueError("Laboratório: máximo de 500.000 pixels.")
    m=r.mask
    if m.shape!=(h,w):raise ValueError("Máscara desalinhada.")
    b=np.zeros_like(m);b[y0:y1,x0:x1]=True
    # Consome o grafo nativo de contenção: a caixa é um nó geométrico, não
    # uma identificação. Máscara fora dela é reportada, não corrigida.
    gh=containment([Region(b,"caixa",object_id=1000),Region(m,r.engine,object_id=1)])
    if not m.any():return None,gh
    u=max(1,round(min(x1-x0,y1-y0)*.13));b2=(max(0,x0-u),max(0,y0-u),min(w,x1+u),min(h,y1+u))
    if b2==(0,0,w,h):b2=(1,1,w-1,h-1)
    r2=grabcut(a,b2,positive,negative,iterations=2)
    acordo=metrics(r2.mask,m)["iou"]
    mu=m.astype("uint8"); k=np.ones((5,5),np.uint8)
    viz=cv2.dilate(mu,k).astype(bool)&~m
    n,_,stat,_=cv2.connectedComponentsWithStats(mu,8)
    maior=max(stat[1:,cv2.CC_STAT_AREA],default=0)/max(1,m.sum())
    dentro=cv2.erode(mu,np.ones((3,3),np.uint8)).astype(bool)
    viz_in=m&~dentro
    bordas=cv2.Canny(cv2.cvtColor(a,cv2.COLOR_RGB2GRAY),35,90)>0
    grad=cv2.dilate(bordas.astype("uint8"),np.ones((3,3),np.uint8)).astype(bool)
    suporte=(grad&viz_in).sum()/max(1,viz_in.sum())
    cor=np.linalg.norm(a[m].mean(axis=0)-a[viz].mean(axis=0))/441.7 if viz.any() else 0.
    return [float(s) for s in (acordo,(m&b).sum()/b.sum(),maior,cor,suporte,min(10,n-2)/10,(m&~b).sum()/m.sum())],gh

def exemplo(im,box,verdade,grupo,positive=()):
    if not isinstance(grupo,str) or not grupo.strip():raise ValueError("Informe a família do objeto.")
    r=grabcut(im,box,positive)
    gt=np.asarray(verdade,dtype=bool)
    if gt.shape!=r.mask.shape or not gt.any():raise ValueError("Máscara de referência vazia ou desalinhada.")
    x,_=sinais(im,box,r,positive)
    iou=metrics(r.mask,gt)["iou"]
    return {"grupo":grupo,"sinais":x,"iou":iou,"revisar":int(iou<.75)}

def ajustar(rows):
    v=[r for r in rows if r["sinais"] is not None]
    if len({r["grupo"] for r in v})<3 or len(v)<16 or len({r['revisar'] for r in v})!=2:
        raise ValueError("Faltam exemplos com ambos rótulos e pelo menos três famílias.")
    X=np.array([r["sinais"] for r in v],float);y=np.array([r["revisar"] for r in v],float)
    centro=X.mean(0);desvio=np.maximum(X.std(0),.025); X=(X-centro)/desvio
    w=np.zeros(X.shape[1]);bias=0.
    for _ in range(850):
        e=(1/(1+np.exp(-np.clip(X@w+bias,-35,35))))-y
        w-=.07*(X.T@e/len(X)+.02*w);bias-=.07*e.mean()
    return dict(versao=VERSAO,sinais=list(NOMES),centro=centro.tolist(),desvio=desvio.tolist(),
                pesos=w.tolist(),bias=float(bias),limiar=.5,treino=len(v))

def score(x,m):
    if x is None:return 1.
    if m.get("versao")!=VERSAO or m.get("sinais")!=list(NOMES):raise ValueError("Modelo de qualidade incompatível.")
    v=(np.asarray(x)-np.asarray(m["centro"]))/np.asarray(m["desvio"])
    z=float(np.clip(v@np.asarray(m["pesos"])+m["bias"],-35,35))
    return 1/(1+float(np.exp(-z)))

def avisar(im,box,r,m,positive=(),negative=()):
    x,gh=sinais(im,box,r,positive,negative)
    p=score(x,m)
    return {"estado":"revisar" if p>=m["limiar"] else "sem_alerta_experimental",
            "risco_sem_calibracao_probabilistica":round(p,5),"sinais":dict(zip(NOMES,x)) if x is not None else None,
            "grafo_contencao":gh,"escopo":"A recomendação não confirma fidelidade nem identidade; máscara original preservada."}

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("experiencias",type=Path);p.add_argument("modelo",type=Path)
    args=p.parse_args();data=json.loads(args.experiencias.read_text(encoding="utf-8"))
    with args.modelo.open("x",encoding="utf-8") as f:json.dump(ajustar(data),f,indent=2,ensure_ascii=False)
