"""Correlate authorized pointer events with observed UI changes; never infer a click from pixels."""
import math

def correlate(before, after, changes, event, *, max_latency_s=1.):
    if not math.isfinite(max_latency_s) or max_latency_s<=0:
        raise ValueError("Invalid latency")
    if any(r.get("schema")!="ota.ui-tracks.v1" for r in (before,after)) or changes.get("schema")!="ota.digital-change.v1":
        raise ValueError("Expected R01 and R03 reports")
    t0,t1,te=(float(v) for v in (before["timestamp_s"],after["timestamp_s"],event["timestamp_s"]))
    if not all(math.isfinite(v) for v in (t0,t1,te)) or not t0<=te<=t1 or t0>=t1:
        raise ValueError("Event must be bracketed by ordered observations")
    if changes.get("timestamp_s")!=t1 or changes.get("previous_timestamp_s")!=t0:
        raise ValueError("Changes must describe the same interval")
    if event.get("source")!="authorized_input_log" or event.get("kind") not in ("pointer_click","pointer_move"):
        raise ValueError("Explicit authorized pointer event required")
    x,y=event["position_px"]; w,h=changes["size_px"]
    if not all(type(v) is int for v in (x,y,w,h)) or not (0<=x<w and 0<=y<h):
        raise ValueError("Pointer outside viewport")
    def contains(box):
        a,b,c,d=box
        return a<=x<c and b<=y<d
    targets=[r["track_id"] for r in before["tracks"] if contains(r["box_xyxy"])]
    overlapping=[r["box_xyxy"] for r in changes["regions"] if contains(r["box_xyxy"])]
    timely=t1-te<=max_latency_s
    status=("localized_change_after_logged_event" if overlapping and timely else
            "other_change_after_logged_event" if changes["regions"] and timely else
            "no_timely_visual_confirmation")
    return {"schema":"ota.action-observation.v1","logged_event":dict(event),"candidate_target_ids":targets,
            "target_id":targets[0] if len(targets)==1 else None,"overlapping_change_boxes":overlapping,
            "status":status,"latency_s":t1-te,"causality_verified":False,"semantic_action":None,
            "requires_review":True}
