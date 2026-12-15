"""Offline review of authorised screen captures; never activates a sensor."""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np


def compare(before, after, threshold=24, min_area=6):
    if (not isinstance(before, np.ndarray) or not isinstance(after, np.ndarray)
        or before.shape != after.shape or before.dtype != np.uint8
        or after.dtype != np.uint8 or before.ndim != 3 or before.shape[2] != 3
        or min(before.shape[:2]) < 16):
        raise ValueError("Aligned uint8 colour frames required")
    if not 1 <= threshold <= 255 or not isinstance(min_area, int) or min_area < 1:
        raise ValueError("Invalid thresholds")
    delta = np.max(cv2.absdiff(before, after), axis=2)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((delta >= threshold).astype(np.uint8), connectivity=8)
    keep = np.zeros(n, bool)
    regions = []
    for i in range(1, n):
        x,y,w,h,area = map(int, stats[i])
        if area < min_area:
            continue
        keep[i] = True
        regions.append(dict(bbox_px=[x,y,w,h], changed_pixels=area))
    mask = keep[labels]
    return dict(changed_fraction=float(mask.mean()), regions=regions, mask=mask)


def review_video(path, limit=300, threshold=24, min_area=6):
    if not Path(path).is_file() or not isinstance(limit,int) or limit < 2:
        raise ValueError("Local video and limit >= 2 required")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        cap.release()
        raise ValueError("Cannot decode video")
    rows = []
    try:
        ok, previous = cap.read()
        if not ok:
            raise ValueError("Empty video")
        fps = cap.get(cv2.CAP_PROP_FPS)
        for i in range(1, limit):
            ok, frame = cap.read()
            if not ok:
                break
            r = compare(previous, frame, threshold, min_area)
            rows.append(dict(frame=i, nominal_seconds=i/fps if np.isfinite(fps) and fps>0 else None,
                             changed_fraction=r["changed_fraction"],regions=r["regions"]))
            previous=frame
    finally:
        cap.release()
    return dict(time_basis="nominal_fps_not_pts", compared_frames=len(rows), transitions=rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("before"); p.add_argument("after",nargs="?")
    p.add_argument("--out",required=True); p.add_argument("--limit",type=int,default=300)
    p.add_argument("--threshold",type=int,default=24);p.add_argument("--min-area",type=int,default=6)
    a=p.parse_args()
    if a.after:
        r=compare(cv2.imread(a.before),cv2.imread(a.after),a.threshold,a.min_area)
        del r["mask"]
    else:
        r=review_video(a.before,a.limit,a.threshold,a.min_area)
    with Path(a.out).open("x",encoding="utf-8") as f:
        json.dump(r,f,indent=2,allow_nan=False)

if __name__=="__main__": main()
