"""Bounded chronological video sampling; candidate evidence, not scene semantics."""
import math
import cv2
import numpy as np

def select(samples, *, window_s=2., max_frames=1800, max_selected=120):
    if not math.isfinite(window_s) or window_s<=0 or type(max_frames)!=int or not 1<=max_frames<=10000 or type(max_selected)!=int or not 1<=max_selected<=500:
        raise ValueError("Invalid video budget")
    selected=[]; best=None; previous=None; last=None; start=None; window=None; count=0; truncated=False
    for timestamp,frame in samples:
        if count>=max_frames:
            truncated=True;break
        if isinstance(timestamp,bool) or not isinstance(timestamp,(float,int)) or not math.isfinite(timestamp) or (last is not None and timestamp<=last):
            raise ValueError("Increasing finite timestamps required")
        a=np.asarray(frame)
        if a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>7680*4320:
            raise ValueError("RGB uint8 frame required")
        # Bounded analysis size, keep aspect ratio; coordinates not reported in this stage.
        h,w=a.shape[:2]; factor=min(1.,320/max(h,w))
        small=cv2.resize(a,(max(1,round(w*factor)),max(1,round(h*factor))),interpolation=cv2.INTER_AREA)
        gray=cv2.cvtColor(small,cv2.COLOR_RGB2GRAY)
        if previous is not None and previous.shape!=gray.shape: raise ValueError("Frame geometry changed")
        sharp=float(cv2.Laplacian(gray,cv2.CV_64F).var())
        change=0. if previous is None else float(cv2.absdiff(gray,previous).mean()/255.)
        exposure=float(((gray>10)&(gray<245)).mean())
        score=.55*min(sharp/500.,1.)+.30*min(change/.2,1.)+.15*exposure
        if start is None: start=float(timestamp)
        index=math.floor((timestamp-start)/window_s)
        if window is not None and index!=window:
            selected.append(best)
            best=None
            if len(selected)>=max_selected:
                truncated=True;break
        record={"sample_index":count,"timestamp_s":float(timestamp),"window_index":index,
                "sharpness_proxy":sharp,"change_proxy":change,"usable_luma_fraction":exposure,"selection_score":score}
        if best is None or score>best["selection_score"]: best=record
        previous=gray;last=timestamp;window=index;count+=1
    if best is not None and len(selected)<max_selected: selected.append(best)
    return {"schema":"ota.video-evidence.v1","processed_samples":count,"selected":selected,
            "truncated":truncated,"window_s":window_s,"semantic_relevance_verified":False}

def from_file(path, *, stride=5, max_frames=1800, window_s=2.,max_selected=120):
    """Decode local video only; nominal FPS is not a verified presentation timestamp."""
    if type(stride)!=int or not 1<=stride<=120: raise ValueError("Invalid frame stride")
    import os
    if not os.path.isfile(path): raise ValueError("Local regular video file required")
    cap=cv2.VideoCapture(os.fspath(path))
    try:
        if not cap.isOpened(): raise ValueError("Cannot open video")
        fps=float(cap.get(cv2.CAP_PROP_FPS))
        if not math.isfinite(fps) or fps<=0: raise ValueError("Nominal FPS unavailable")
        def stream():
            i=0
            while True:
                if not cap.grab(): break
                if i%stride==0:
                    ok,bgr=cap.retrieve()
                    if not ok or bgr is None: raise ValueError("Video decode failed")
                    yield i/fps,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
                i+=1
        out=select(stream(),window_s=window_s,max_frames=max_frames,max_selected=max_selected)
        out.update(time_basis="nominal_fps",nominal_fps=fps,stride=stride)
        for row in out["selected"]: row["frame_index"]=row["sample_index"]*stride
        return out
    finally: cap.release()
