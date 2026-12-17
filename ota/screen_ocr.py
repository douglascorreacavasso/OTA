"""OCR of an explicit local screenshot, with word boxes and confidence."""
import argparse
import csv
import io
import json
import re
import subprocess
from pathlib import Path
import cv2
import numpy as np


def read_words(image, language="eng", min_confidence=45, timeout=30):
    if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8
        or image.ndim!=3 or image.shape[2]!=3 or min(image.shape[:2])<16):
        raise ValueError("Expected BGR uint8 screenshot")
    if (not re.fullmatch(r"[A-Za-z0-9_]+(?:\+[A-Za-z0-9_]+)*",language)
        or not np.isfinite(min_confidence) or not 0<=min_confidence<=100
        or not np.isfinite(timeout) or timeout<=0):
        raise ValueError("Invalid OCR configuration")
    ok,buf=cv2.imencode(".png",image)
    if not ok:raise ValueError("Cannot encode screenshot")
    try:
        process=subprocess.run(["tesseract","stdin","stdout","-l",language,"--psm","11","tsv"],
                               input=buf.tobytes(),stdout=subprocess.PIPE,stderr=subprocess.PIPE,
                               check=True,timeout=timeout)
    except FileNotFoundError as exc:
        raise RuntimeError("Tesseract is required") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError("Tesseract failed; verify installed languages") from exc
    rows=[]
    for row in csv.DictReader(io.StringIO(process.stdout.decode("utf-8")),delimiter="\t"):
        word=(row.get("text") or "").strip()
        if row.get("level")!="5" or not word:continue
        confidence=float(row["conf"])
        if confidence<min_confidence:continue
        x,y,w,h=(int(row[k]) for k in ("left","top","width","height"))
        if w<=0 or h<=0 or x<0 or y<0 or x+w>image.shape[1] or y+h>image.shape[0]:continue
        rows.append(dict(text=word,bbox_px=[x,y,w,h],confidence=confidence))
    return dict(engine="tesseract",language=language,words=rows,
                confidence_kind="engine_score_not_calibrated_probability")


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image");p.add_argument("--out",required=True)
    p.add_argument("--language",default="eng");p.add_argument("--min-confidence",type=float,default=45)
    a=p.parse_args()
    r=read_words(cv2.imread(a.image),a.language,a.min_confidence)
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,ensure_ascii=False,indent=2,allow_nan=False)

if __name__=="__main__":main()
