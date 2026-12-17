"""Align visual observations and supplied speech segments on a declared common timeline."""
import math

def _interval(a,b):
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in (a,b)) or not 0<=a<b:
        raise ValueError("Invalid time interval")
    return float(a),float(b)

def align(scene_report, transcript, *, audio_offset_s=0., max_items=5000):
    if scene_report.get("schema")!="ota.scene-events.v1" or transcript.get("schema")!="perception.transcript.v1":
        raise ValueError("Expected scene and transcript reports")
    if isinstance(audio_offset_s,bool) or not isinstance(audio_offset_s,(int,float)) or not math.isfinite(audio_offset_s) or type(max_items) is not int or not 1<=max_items<=10000:
        raise ValueError("Invalid offset or budget")
    events=scene_report["events"];segments=transcript["segments"]
    if len(events)+len(segments)>max_items:raise ValueError("Timeline budget exceeded")
    audio=[];previous=-1
    for i,s in enumerate(segments):
        a,b=_interval(s["start_s"],s["end_s"])
        if a<previous or not isinstance(s["text"],str) or not s["text"].strip():raise ValueError("Invalid transcript order/text")
        a+=audio_offset_s;b+=audio_offset_s
        if not math.isfinite(a) or not math.isfinite(b):raise ValueError("Offset overflow")
        audio.append({"segment_index":i,"interval_s":[a,b],"text":s["text"]})
        previous=s["start_s"]
    links=[]; used=set(); previous=-1
    for i,e in enumerate(events):
        a,b=_interval(*e["interval_s"])
        if a<previous:raise ValueError("Visual events must be ordered")
        candidates=[]
        for s in audio:
            c,d=s["interval_s"];overlap=min(b,d)-max(a,c)
            if overlap>0:
                candidates.append({"segment_index":s["segment_index"],"overlap_s":overlap})
                used.add(s["segment_index"])
        links.append({"event_index":i,"kind":e["kind"],"interval_s":[a,b],"speech_candidates":candidates,
                      "status":"temporal_overlap" if candidates else "no_overlapping_speech"})
        previous=a
    return {"schema":"ota.av-timeline.v1","audio_offset_s":float(audio_offset_s),"visual_events":links,
            "speech":audio,"unlinked_speech_indices":[s["segment_index"] for s in audio if s["segment_index"] not in used],
            "clock_alignment_verified":False,"causality_verified":False,"requires_review":True,
            "source_truncated":bool(scene_report.get("truncated") or transcript.get("truncated"))}
