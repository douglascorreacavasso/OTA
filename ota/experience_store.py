"""Persistent reviewed demonstration patterns, not executable macros or neural training."""
import hashlib
import json
import math
import re
import sqlite3
from pathlib import Path

KINDS={"pointer_click","pointer_move"}
STATUSES={"localized_change_after_logged_event","other_change_after_logged_event","no_timely_visual_confirmation"}

def _encode(value):
    return json.dumps(value,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(",",":"))

class ExperienceStore:
    def __init__(self,path,*,max_sessions=10000):
        if type(max_sessions) is not int or not 1<=max_sessions<=100000:
            raise ValueError("Invalid experience budget")
        self.limit=max_sessions;self.db=sqlite3.connect(Path(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS demonstrations (digest TEXT PRIMARY KEY, signature TEXT NOT NULL, decision TEXT NOT NULL CHECK(decision IN ('accepted','rejected')))")
        self.db.commit()

    def record(self,report,session_index,*,decision):
        if report.get("schema")!="ota.procedure-observation.v1" or decision not in ("accepted","rejected"):
            raise ValueError("Reviewed procedure and explicit review decision required")
        sessions=report["sessions"]
        if type(session_index) is not int or not 0<=session_index<len(sessions):raise ValueError("Invalid session index")
        steps=sessions[session_index]["steps"]
        if not 1<=len(steps)<=4096:raise ValueError("Invalid session size")
        signature=[]; evidence=[];previous=None
        for step in steps:
            k,s,d,t=step["kind"],step["visual_status"],step["evidence_sha256"],step["time_s"]
            if k not in KINDS or s not in STATUSES or not isinstance(d,str) or not re.fullmatch(r"[a-f0-9]{64}",d):
                raise ValueError("Invalid step evidence")
            if isinstance(t,bool) or not isinstance(t,(int,float)) or not math.isfinite(t) or (previous is not None and t<=previous):
                raise ValueError("Invalid step time")
            signature.append([k,s]);evidence.append(d);previous=t
        if len(set(evidence))!=len(evidence):raise ValueError("Duplicate evidence within session")
        digest=hashlib.sha256(_encode(evidence).encode()).hexdigest()
        sig=_encode(signature)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            existing=self.db.execute("SELECT signature,decision FROM demonstrations WHERE digest=?",(digest,)).fetchone()
            if existing is not None:
                if existing!=(sig,decision):raise ValueError("Conflicting review; existing evidence preserved")
                return {"digest":digest,"inserted":False}
            if self.db.execute("SELECT COUNT(*) FROM demonstrations").fetchone()[0]>=self.limit:raise ValueError("Experience budget exceeded")
            self.db.execute("INSERT INTO demonstrations VALUES (?,?,?)",(digest,sig,decision))
        return {"digest":digest,"inserted":True}

    def patterns(self,*,min_accepted=2,limit=100):
        if type(min_accepted) is not int or not 1<=min_accepted<=100000 or type(limit) is not int or not 1<=limit<=1000:
            raise ValueError("Invalid query limits")
        rows=self.db.execute("""SELECT signature,SUM(decision='accepted'),SUM(decision='rejected')
          FROM demonstrations GROUP BY signature HAVING SUM(decision='accepted')>=?
          ORDER BY SUM(decision='accepted') DESC, signature LIMIT ?""",(min_accepted,limit)).fetchall()
        return {"schema":"ota.reviewed-experience.v1","patterns":[{"signature":json.loads(s),"accepted":a,"rejected":r,
                    "status":"review_conflict" if r else "repeated_reviewed_pattern"} for s,a,r in rows],
                "semantic_equivalence_verified":False,"neural_training_performed":False,"execution_authorized":False}

    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
