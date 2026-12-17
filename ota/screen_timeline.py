"""Ordered local screen-event memory with input hashes; not an action log."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np
from .screen_events import events
from .screen_ocr import read_words


def build(paths,language="eng",*,reader=read_words):
    if not 2<=len(paths)<=100:raise ValueError("Provide 2–100 ordered local captures")
    frames=[];transitions=[];previous=None;old=None
    for i,item in enumerate(paths):
        path=Path(item)
        if not path.is_file() or path.stat().st_size>64*1024*1024:
            raise ValueError("Missing image or image file exceeds 64 MiB")
        raw=path.read_bytes()
        image=cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)
        if image is None or min(image.shape[:2])<16 or image.shape[0]*image.shape[1]>7680*4320:
            raise ValueError("Unsupported image or dimensions")
        if previous is not None and previous.shape!=image.shape:
            raise ValueError("Aligned captures with identical dimensions required")
        words=reader(image,language)["words"]
        frames.append(dict(index=i,sha256=sha256(raw).hexdigest(),size_px=[image.shape[1],image.shape[0]],
                           detected_words=len(words)))
        if previous is not None:
            report=events(previous,image,old,words)
            transitions.append(dict(before_frame=i-1,after_frame=i,**report))
        previous,old=image,words
    return dict(schema="ota-screen-timeline-v1",time_basis="explicit_input_order_no_timestamps",
                contains_screen_text=True,pixels_saved=False,action_inference="not_established",
                frames=frames,transitions=transitions)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("frames",nargs="+");p.add_argument("--out",required=True)
    p.add_argument("--language",default="eng");p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Confirm authorized local text export")
    if Path(a.out).exists():p.error("Output exists")
    r=build(a.frames,a.language)
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,ensure_ascii=False,allow_nan=False)

if __name__=="__main__":main()
