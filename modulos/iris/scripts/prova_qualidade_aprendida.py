"""Teste de segmentação de objetos sintéticos próprios, separado por família."""
import argparse
import json
from pathlib import Path
import numpy as np
import cv2
from iris.qualidade import exemplo, ajustar, score

GRUPOS={"treino":("caneca","livro","vaso"),"calibracao":("prato",),"teste":("garrafa","estojo","caixa")}
def caso(tipo,k):
    N=96;rng=np.random.default_rng(k+sum(map(ord,tipo))*17)
    m=np.zeros((N,N),np.uint8); dx,dy=map(int,rng.integers(-8,9,2))
    def rec(a,b):cv2.rectangle(m,(a[0]+dx,a[1]+dy),(b[0]+dx,b[1]+dy),255,-1)
    def poly(p):cv2.fillPoly(m,[np.array(p,dtype=np.int32)+[dx,dy]],255)
    if tipo=="caneca":
        rec((29,29),(59,68));cv2.ellipse(m,(59+dx,44+dy),(13,11),0,0,360,255,4)
    elif tipo=="livro":poly([(25,26),(70,30),(67,68),(21,63)])
    elif tipo=="vaso":poly([(27,27),(69,27),(62,69),(34,69)])
    elif tipo=="prato":cv2.ellipse(m,(48+dx,48+dy),(26,19),0,0,360,255,-1)
    elif tipo=="garrafa":
        poly([(40,20),(57,20),(56,34),(64,40),(66,72),(32,72),(32,40),(40,33)])
    elif tipo=="estojo":poly([(24,36),(63,31),(73,58),(68,65),(25,66),(20,42)])
    else:poly([(22,34),(52,23),(71,34),(71,66),(47,73),(22,62)])
    gt=m>0;yy,xx=np.where(gt);x0,y0,x1,y1=int(xx.min()),int(yy.min()),int(xx.max()+1),int(yy.max()+1)
    a=np.clip(rng.normal(115,6,(N,N,3)),0,255).astype(np.uint8)
    cor=np.array((35,178,91) if k%5!=3 else (122,119,125))
    a[gt]=np.clip(cor+rng.normal(0,8,(gt.sum(),3)),0,255)
    box=[x0-5,y0-5,x1+5,y1+5]
    if k%5==1:box[0]+=int((x1-x0)*.23)+5 # caixa incompleta
    if k%5==2:
        cv2.ellipse(a,(min(91,x1+4),y0+12),(16,19),0,0,360,tuple(map(int,cor)),-1)
        box[2]=min(94,x1+20)
    if k%5==4:
        grad=np.linspace(-45,45,N)[None,:,None];a=np.clip(a.astype(float)+grad,0,255).astype(np.uint8)
    pos=[(int(np.median(xx)),int(np.median(yy)))] # ponto humano simulado, conhecido pelo anotador
    return a,box,gt,pos

def met(y,p):
    y=np.asarray(y,bool);p=np.asarray(p,bool);tp=int((y&p).sum());fp=int((~y&p).sum());tn=int((~y&~p).sum());fn=int((y&~p).sum())
    return dict(tp=tp,fp=fp,tn=tn,fn=fn,recall=tp/max(1,tp+fn),precisao=tp/max(1,tp+fp),
                f1=2*tp/max(1,2*tp+fp+fn),acuracia_balanceada=(tp/max(1,tp+fn)+tn/max(1,tn+fp))/2)
def escolher(y,s):
    return max(sorted(set(s)|{float(max(s)+1)}),key=lambda t:(met(y,np.asarray(s)>=t)["f1"],t))
def main(out):
    cv2.setNumThreads(1);cv2.setRNGSeed(20261222)
    def medir(t,k):
        a,b,gt,pos=caso(t,k)
        return exemplo(a,b,gt,t,pos)
    ds={n:[medir(t,k) for t in ts for k in range(15)] for n,ts in GRUPOS.items()}
    m=ajustar(ds["treino"])
    v=ds["calibracao"]; t=ds["teste"];yv=[r["revisar"] for r in v];yt=[r["revisar"] for r in t]
    vb=[score(r["sinais"],m) for r in v];mt=[score(r["sinais"],m) for r in t]
    def estabilidade(rows):return [1-r["sinais"][0] if r["sinais"] else 1. for r in rows]
    tv=escolher(yv,vb);tb=escolher(yv,estabilidade(v));m["limiar"]=tv
    def univariado(rows,j,dir):
        return [dir*r["sinais"][j] if r["sinais"] else 2. for r in rows]
    candidatos=[]
    for j in range(len(m["sinais"])):
        for dir in (-1.,1.):
            sv=univariado(v,j,dir); lim=escolher(yv,sv)
            candidatos.append((met(yv,np.asarray(sv)>=lim)["f1"],j,dir,lim))
    _,j,dir,lim=max(candidatos)
    mono=met(yt,np.asarray(univariado(t,j,dir))>=lim)
    rel={"natureza":"formas sintéticas próprias; caixas boas, deslocadas e distrações fotométricas; sem pessoas",
         "grupos":GRUPOS,"contagens":{k:len(vv) for k,vv in ds.items()},"iou_medio_mascara_nativa":float(np.mean([r["iou"] for r in t])),
         "iou_alarme":.75,"limiar_estabilidade":tb,"limiar_aprendido":tv,
         "sem_alarme_nativo":met(yt,[False]*len(t)),"baseline_estabilidade":met(yt,np.asarray(estabilidade(t))>=tb),
         "baseline_melhor_sinal_unico":mono,"sinal_unico":{"nome":m["sinais"][j],"direcao":dir,"limiar":lim},
         "aprendido":met(yt,np.asarray(mt)>=tv),"casos_teste":t,
         "limitacao":"Revisa a qualidade, não altera máscara; IoU usa referência conhecida só na bancada. Não é probabilidade calibrada."}
    out.mkdir(parents=True,exist_ok=True)
    for path,obj in {"resultado.json":rel,"modelo.json":m,"experiencias-treino.json":ds["treino"]}.items():
        (out/path).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps({k:v for k,v in rel.items() if k!="casos_teste"},ensure_ascii=False,indent=2))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("saida",type=Path);main(p.parse_args().saida)
