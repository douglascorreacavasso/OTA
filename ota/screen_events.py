"""Evidence-based changes in OCR-visible screen text; no inference of user actions."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
from .screen_review import compare
from .screen_ocr import read_words


def _box(row, shape):
    x,y,w,h=row["bbox_px"]
    if any(type(v) is not int for v in (x,y,w,h)) or min(x,y)<0 or min(w,h)<1 or x+w>shape[1] or y+h>shape[0]:
        raise ValueError("Invalid OCR box")
    if not isinstance(row["text"],str) or not row["text"].strip():raise ValueError("Invalid OCR word")
    return x,y,w,h


def _iou(a,b):
    x,y,w,h=a;X,Y,W,H=b
    i=max(0,min(x+w,X+W)-max(x,X))*max(0,min(y+h,Y+H)-max(y,Y))
    return i/(w*h+W*H-i)


def events(before,after,old,new,min_overlap=.3):
    """Report only local text differences supported by changed pixels."""
    if not np.isfinite(min_overlap) or not 0<min_overlap<=1:raise ValueError("Invalid overlap")
    mask=compare(before,after)["mask"]
    if len(old)>2000 or len(new)>2000:raise ValueError("Too many OCR words")
    a=[_box(r,mask.shape) for r in old];b=[_box(r,mask.shape) for r in new]
    def evidence(box):
        x,y,w,h=box
        return float(mask[y:y+h,x:x+w].mean())
    matched_a=set();matched_b=set();rows=[]
    candidates=[]
    for i,box in enumerate(a):
        for j,other in enumerate(b):
            overlap=_iou(box,other)
            if overlap>=min_overlap:
                candidates.append((old[i]["text"]==new[j]["text"],overlap,i,j))
    for _,overlap,i,j in sorted(candidates,reverse=True):
        if i in matched_a or j in matched_b:continue
        matched_a.add(i);matched_b.add(j)
        if old[i]["text"]!=new[j]["text"]:
            support=max(evidence(a[i]),evidence(b[j]))
            if support>=.04:
                rows.append(dict(kind="text_replacement_candidate",before=old[i]["text"],after=new[j]["text"],
                                 before_box=list(a[i]),after_box=list(b[j]),pixel_change_fraction=support))
    for words,boxes,matched,kind in ((old,a,matched_a,"text_no_longer_detected"),(new,b,matched_b,"text_newly_detected")):
        for i,box in enumerate(boxes):
            support=evidence(box)
            if i not in matched and support>=.04:
                rows.append(dict(kind=kind,text=words[i]["text"],bbox_px=list(box),pixel_change_fraction=support))
    return dict(events=rows,changed_fraction=float(mask.mean()),basis="ocr_and_aligned_pixel_change",
                action_inference="not_established",contains_screen_text=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before");p.add_argument("after");p.add_argument("--out",required=True)
    p.add_argument("--language",default="eng");p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Confirm local review and permission to export visible text")
    if Path(a.out).exists():p.error("Output exists")
    first,second=[cv2.imread(x) for x in (a.before,a.after)]
    compare(first,second)
    result=events(first,second,read_words(first,a.language)["words"],read_words(second,a.language)["words"])
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)

if __name__=="__main__":main()
