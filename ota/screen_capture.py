"""Explicit, bounded, local screen review; never saves screen pixels."""
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from .screen_review import compare


def validate(bbox, frames, interval):
    if (len(bbox)!=4 or any(type(x) is not int for x in bbox)
        or bbox[2]-bbox[0]<16 or bbox[3]-bbox[1]<16
        or (bbox[2]-bbox[0])*(bbox[3]-bbox[1])>7680*4320):
        raise ValueError("Select a valid screen rectangle (maximum 8K pixels)")
    if type(frames) is not int or not 2<=frames<=300 or not np.isfinite(interval) or not .2<=interval<=10:
        raise ValueError("Require 2–300 frames, interval 0.2–10 seconds")


def observe(bbox, frames=10, interval=.5, *, capture=None, clock=time.monotonic, sleep=time.sleep,
            progress=None):
    validate(bbox,frames,interval)
    if capture is None:
        from PIL import ImageGrab
        def capture(box):
            return cv2.cvtColor(np.asarray(ImageGrab.grab(bbox=box).convert("RGB")),cv2.COLOR_RGB2BGR)
    before=None; rows=[]; start=clock()
    for i in range(frames):
        if progress is not None:progress(i+1,frames)
        image=capture(tuple(bbox))
        if (not isinstance(image,np.ndarray) or image.dtype!=np.uint8
            or image.shape!=(bbox[3]-bbox[1],bbox[2]-bbox[0],3)):
            raise ValueError("Screen backend returned a different size or format; check DPI/permissions")
        stamp=clock()-start
        if before is not None:
            r=compare(before,image)
            rows.append(dict(frame=i,elapsed_s=stamp,changed_fraction=r["changed_fraction"],
                             regions=r["regions"]))
        before=image.copy()
        if i+1<frames:sleep(interval)
    return dict(source="explicit_screen_rectangle",bbox_screen_px=list(bbox),frames=frames,
                time_basis="monotonic_capture_return",coordinates="relative_to_rectangle",
                pixels_saved=False,transitions=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bbox",nargs=4,type=int,required=True)
    p.add_argument("--frames",type=int,default=10);p.add_argument("--interval",type=float,default=.5)
    p.add_argument("--out",required=True);p.add_argument("--consent",action="store_true")
    a=p.parse_args()
    if not a.consent:p.error("Confirm that you authorize the selected screen rectangle with --consent")
    validate(a.bbox,a.frames,a.interval)
    if Path(a.out).exists():p.error("Output already exists")
    print("Observacao local limitada; Ctrl+C interrompe. Nenhum pixel sera gravado.",flush=True)
    r=observe(a.bbox,a.frames,a.interval,progress=lambda i,n:print(f"Captura {i}/{n}",flush=True))
    with Path(a.out).open("x",encoding="utf-8") as f:json.dump(r,f,indent=2,allow_nan=False)

if __name__=="__main__":main()
