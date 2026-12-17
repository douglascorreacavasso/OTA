"""Conservative temporal association of visual UI candidates, without action inference."""
import math
from .ui_components import detect

def _box(value,w,h):
    if len(value)!=4 or any(type(v) is not int for v in value):
        raise ValueError("Integer xyxy box required")
    x,y,u,v=value
    if not (0<=x<u<=w and 0<=y<v<=h):
        raise ValueError("Box outside image")
    return tuple(value)

def _cost(a,b,gate):
    aw,ah=a[2]-a[0],a[3]-a[1]
    bw,bh=b[2]-b[0],b[3]-b[1]
    ratio=max(aw/bw,bw/aw,ah/bh,bh/ah)
    distance=math.hypot((a[0]+a[2]-b[0]-b[2])/2,(a[1]+a[3]-b[1]-b[3])/2)
    if ratio>1.5 or distance>gate: return None
    return distance/gate+abs(math.log(ratio))

class UITracker:
    """One session per fixed digital viewport. Missing detections are not actions."""
    def __init__(self, *, gate_px=40., max_gap_s=1., ambiguity=.12):
        if not all(math.isfinite(v) for v in (gate_px,max_gap_s,ambiguity)) or min(gate_px,max_gap_s)<=0 or ambiguity<0:
            raise ValueError("Invalid association thresholds")
        self.gate,self.gap,self.margin=gate_px,max_gap_s,ambiguity
        self._tracks={}; self._next=1; self._last=None; self._size=None

    def update(self, report, timestamp):
        if isinstance(timestamp,bool) or not isinstance(timestamp,(int,float)) or not math.isfinite(timestamp) or (self._last is not None and timestamp<=self._last):
            raise ValueError("Strictly increasing seconds required")
        if report.get("schema")!="ota.ui-regions.v1": raise ValueError("Expected UI region report")
        w,h=report["size_px"]
        if any(type(v) is not int or v<=0 for v in (w,h)) or (self._size is not None and self._size!=(w,h)):
            raise ValueError("Viewport changed; start a new session")
        boxes=[_box(r["box_xyxy"],w,h) for r in report["regions"]]
        if len(boxes)>1024: raise ValueError("Too many regions")
        old={i:r for i,r in self._tracks.items() if timestamp-r[1]<=self.gap}
        by_old={i:[] for i in old}; by_new={j:[] for j in range(len(boxes))}
        for i,(a,t,age) in old.items():
            for j,b in enumerate(boxes):
                cost=_cost(a,b,self.gate)
                if cost is not None:
                    by_old[i].append((cost,j)); by_new[j].append((cost,i))
        def unique(options):
            options=sorted(options)
            if not options or (len(options)>1 and options[1][0]-options[0][0]<=self.margin): return None
            return options[0][1]
        matches={}
        for j,options in by_new.items():
            i=unique(options)
            if i is not None and unique(by_old[i])==j: matches[j]=i
        output=[]; tracks={}
        for j,b in enumerate(boxes):
            i=matches.get(j); delta=None
            if i is None:
                i=self._next; self._next+=1; age=1
                status="ambiguous_new" if by_new[j] else "new_observation"
            else:
                a,t,age=old[i]; age+=1; status="associated_candidate"
                delta=[(b[0]+b[2]-a[0]-a[2])/2,(b[1]+b[3]-a[1]-a[3])/2]
            tracks[i]=(b,float(timestamp),age)
            output.append({"track_id":i,"box_xyxy":list(b),"observations":age,"status":status,
                           "center_delta_px":delta,"semantic_role":None,"action":None})
        missing=[i for i in old if i not in matches.values()]
        # Retain only unambiguous missing tracks; ambiguous associations must not be resurrected.
        for i in missing:
            if not by_old[i]: tracks[i]=old[i]
        self._tracks=tracks; self._last=float(timestamp); self._size=(w,h)
        return {"schema":"ota.ui-tracks.v1","timestamp_s":float(timestamp),"tracks":output,
                "not_observed_ids":missing,"identity_verified":False}

    def observe(self, frame, timestamp, **kwargs):
        return self.update(detect(frame,**kwargs),timestamp)
