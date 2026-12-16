"""Build reviewable procedures from R04 observations; never execute actions."""
import hashlib
import json
import math

def summarize(observations, *, max_gap_s=3., max_events=4096):
    if not math.isfinite(max_gap_s) or max_gap_s<=0 or type(max_events) is not int or not 1<=max_events<=10000:
        raise ValueError("Invalid procedure limits")
    sessions=[]; current=[]; previous=None
    for n,o in enumerate(observations):
        if n>=max_events: raise ValueError("Event budget exceeded")
        if o.get("schema")!="ota.action-observation.v1": raise ValueError("Expected R04 observation")
        e=o["logged_event"]
        if e.get("source")!="authorized_input_log" or e.get("kind") not in ("pointer_click","pointer_move"):
            raise ValueError("Authorized event required")
        t=e["timestamp_s"]
        if isinstance(t,bool) or not isinstance(t,(float,int)) or not math.isfinite(t) or (previous is not None and t<=previous):
            raise ValueError("Events must strictly increase")
        status=o["status"]
        if status not in ("localized_change_after_logged_event","other_change_after_logged_event","no_timely_visual_confirmation"):
            raise ValueError("Unknown evidence status")
        target=o.get("target_id")
        if target is not None and (type(target) is not int or target<1): raise ValueError("Invalid target")
        if previous is not None and t-previous>max_gap_s:
            sessions.append(current);current=[]
        evidence=hashlib.sha256(json.dumps(o,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()).hexdigest()
        current.append({"step":len(current)+1,"kind":e["kind"],"time_s":float(t),
                        "target_candidate":target,"visual_status":status,"evidence_sha256":evidence,
                        "semantic_action":None,"requires_review":True})
        previous=t
    if current: sessions.append(current)
    patterns={}
    for steps in sessions:
        # Only structural sequence of observed event kinds and visual statuses, not semantic equality.
        signature=tuple((s["kind"],s["visual_status"]) for s in steps)
        patterns[signature]=patterns.get(signature,0)+1
    return {"schema":"ota.procedure-observation.v1","sessions":[{"steps":s,"duration_s":s[-1]["time_s"]-s[0]["time_s"]} for s in sessions],
            "structural_patterns":[{"signature":[list(x) for x in k],"occurrences":v} for k,v in patterns.items()],
            "event_count":sum(map(len,sessions)),"semantic_equivalence_verified":False,"execution_authorized":False}
