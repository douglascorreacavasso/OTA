"""Join reviewed demonstration evidence to local visual retrieval without executing it."""
import sqlite3
import re
from pathlib import Path
from .visual_memory import VisualMemory
from .experience_store import ExperienceStore

class ContextMemory:
    def __init__(self,path,*,max_links=10000):
        if type(max_links) is not int or not 1<=max_links<=50000:raise ValueError("Invalid link budget")
        self.path=Path(path);self.limit=max_links
        # Both existing engines share the same SQLite database.
        self.visual=VisualMemory(self.path)
        try:
            self.experience=ExperienceStore(self.path)
            self.db=sqlite3.connect(self.path)
            self.db.execute("CREATE TABLE IF NOT EXISTS context_links (appearance TEXT NOT NULL, demonstration TEXT NOT NULL, PRIMARY KEY(appearance,demonstration))")
            self.db.commit()
        except Exception:
            self.visual.close()
            if hasattr(self,"experience"):self.experience.close()
            if hasattr(self,"db"):self.db.close()
            raise

    def link(self,rgb,demonstration_digest,*,reviewed):
        if reviewed is not True or not isinstance(demonstration_digest,str) or not re.fullmatch(r"[a-f0-9]{64}",demonstration_digest):
            raise ValueError("Explicit reviewed association required")
        row=self.db.execute("SELECT decision FROM demonstrations WHERE digest=?",(demonstration_digest,)).fetchone()
        if row!=("accepted",):raise ValueError("Accepted demonstration required")
        image_digest=self.visual.add(rgb)
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")
            key=(image_digest,demonstration_digest)
            if self.db.execute("SELECT 1 FROM context_links WHERE appearance=? AND demonstration=?",key).fetchone():
                return {"appearance":image_digest,"demonstration":demonstration_digest,"inserted":False}
            if self.db.execute("SELECT COUNT(*) FROM context_links").fetchone()[0]>=self.limit:raise ValueError("Link budget exceeded")
            self.db.execute("INSERT INTO context_links VALUES (?,?)",key)
        return {"appearance":image_digest,"demonstration":demonstration_digest,"inserted":True}

    def retrieve(self,rgb,*,k=5,min_similarity=.8):
        if isinstance(min_similarity,bool) or not isinstance(min_similarity,(int,float)) or not 0<=min_similarity<=1:
            raise ValueError("Invalid similarity threshold")
        hits=[]
        for image in self.visual.query(rgb,k):
            if image["appearance_similarity"]<min_similarity:continue
            rows=self.db.execute("""SELECT d.digest,d.signature FROM context_links l JOIN demonstrations d
              ON l.demonstration=d.digest WHERE l.appearance=? AND d.decision='accepted'
              ORDER BY d.digest LIMIT 101""",(image["digest"],)).fetchall()
            if len(rows)>100:raise ValueError("Association result budget exceeded")
            import json
            for digest,signature in rows:
                conflicts=self.db.execute("SELECT COUNT(*) FROM demonstrations WHERE signature=? AND decision='rejected'",(signature,)).fetchone()[0]
                hits.append({"appearance":image["digest"],"appearance_similarity":image["appearance_similarity"],
                             "demonstration":digest,"signature":json.loads(signature),"rejected_same_signature":conflicts,
                             "status":"review_conflict" if conflicts else "reviewed_association_candidate"})
        return {"schema":"ota.context-memory.v1","matches":hits,"semantic_identity_verified":False,
                "neural_training_performed":False,"execution_authorized":False}
    def close(self):
        try:self.db.close()
        finally:
            try:self.experience.close()
            finally:self.visual.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
