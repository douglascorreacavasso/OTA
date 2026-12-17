"""Conservative UI candidates from visible rectangular borders and OCR words."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .screen_ocr import read_words


def candidates(image,words,minimum=24):
    if not isinstance(image,np.ndarray) or image.dtype!=np.uint8 or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<32:
        raise ValueError("Expected uint8 BGR screenshot")
    if type(minimum) is not int or minimum<12 or len(words)>2000:raise ValueError("Invalid limits")
    h,w=image.shape[:2]
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    edge=cv2.Canny(gray,50,150)
    curves,_=cv2.findContours(edge,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in curves:
        p=cv2.arcLength(c,True)
        if p<=0:continue
        poly=cv2.approxPolyDP(c,.02*p,True)
        if len(poly)!=4 or not cv2.isContourConvex(poly):continue
        x,y,bw,bh=cv2.boundingRect(poly)
        if bw<minimum or bh<minimum or bw*bh>.75*w*h:continue
        if cv2.contourArea(poly)/(bw*bh)<.83:continue
        # Only axis-aligned near-rectangles; do not label them buttons.
        expected=np.array([[x,y],[x+bw-1,y],[x,y+bh-1],[x+bw-1,y+bh-1]])
        if np.max(np.min(np.linalg.norm(poly[:,0,None,:]-expected[None,:,:],axis=2),axis=1))>max(3,min(bw,bh)*.08):continue
        boxes.append((x,y,bw,bh))
    unique=[]
    for box in sorted(boxes,key=lambda b:b[2]*b[3],reverse=True):
        if not any(max(abs(a-b) for a,b in zip(box,q))<=6 for q in unique):
            unique.append(box)
        if len(unique)>=500:break
    unique.sort(key=lambda b:(b[1],b[0]))
    rows=[dict(id=i,bbox_px=list(b),kind="rectangular_ui_candidate",label_words=[],parent_id=None) for i,b in enumerate(unique)]
    def contains(a,b):
        x,y,w,h=a;X,Y,W,H=b
        return x<=X and y<=Y and X+W<=x+w and Y+H<=y+h
    for row in rows:
        b=row["bbox_px"]
        parents=[r for r in rows if r is not row and r["bbox_px"][2]*r["bbox_px"][3]>b[2]*b[3] and contains(r["bbox_px"],b)]
        if parents:row["parent_id"]=min(parents,key=lambda r:r["bbox_px"][2]*r["bbox_px"][3])["id"]
    unassigned=[]
    for word in words:
        b=word["bbox_px"]
        if len(b)!=4 or any(type(x) is not int for x in b) or min(b[:2])<0 or min(b[2:])<=0 or b[0]+b[2]>w or b[1]+b[3]>h:
            raise ValueError("Invalid OCR box")
        matches=[r for r in rows if contains(r["bbox_px"],b)]
        if matches:min(matches,key=lambda r:r["bbox_px"][2]*r["bbox_px"][3])["label_words"].append(word["text"])
        else:unassigned.append(word["text"])
    return dict(elements=rows,unassigned_words=unassigned,role="unknown",basis="visible_rectangles_and_ocr",interaction_verified=False)


def inspect(image,language="eng",reader=read_words,*,model=None,role_threshold=.8):
    """Bounded second OCR pass inside unlabeled candidate borders."""
    initial=reader(image,language)["words"]
    report=candidates(image,initial)
    empty=[r for r in report["elements"] if not r["label_words"]]
    # Prefer inner regions; do not OCR giant nested panels repeatedly.
    empty.sort(key=lambda r:r["bbox_px"][2]*r["bbox_px"][3])
    for row in empty[:20]:
        if any(q["parent_id"]==row["id"] for q in report["elements"]):continue
        x,y,w,h=row["bbox_px"]
        pad=5
        if min(w,h)<2*pad+16:continue
        crop=image[y+pad:y+h-pad,x+pad:x+w-pad]
        words=reader(crop,language)["words"]
        row["label_words"]=[q["text"] for q in words]
        if words:row["label_basis"]="interior_ocr"
    if model is not None:
        from .ui_learning import predict
        # Validate even when no boxes were detected; malformed models must not appear successful.
        predict(np.zeros((16,16,3),np.uint8),model,role_threshold)
        for row in report["elements"]:
            x,y,w,h=row["bbox_px"]
            row["visual_role"]=predict(image[y:y+h,x:x+w],model,role_threshold)
        report["role_model_status"]="explicit_candidate_model_not_deployment_approved"
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image");p.add_argument("--out",required=True);p.add_argument("--language",default="eng");p.add_argument("--consent",action="store_true")
    p.add_argument("--role-model",help="Explicit local candidate model JSON")
    p.add_argument("--role-threshold",type=float,default=.8)
    a=p.parse_args()
    if not a.consent:p.error("Authorize local export of visible text")
    if Path(a.out).exists():p.error("Output exists")
    im=cv2.imread(a.image)
    model=json.loads(Path(a.role_model).read_text(encoding="utf-8")) if a.role_model else None
    result=inspect(im,a.language,model=model,role_threshold=a.role_threshold)
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)

if __name__=="__main__":main()
