"""Local appearance retrieval with OpenCV descriptors and FAISS; no face identity or training."""
import hashlib
import sqlite3
from pathlib import Path
import cv2
import numpy as np

DIM=4*8*8*8
DESCRIPTOR="rgb-spatial-hist-2x2-v1"

def describe(rgb):
    a=np.asarray(rgb)
    if a.ndim!=3 or a.shape[2]!=3 or a.dtype!=np.uint8 or min(a.shape[:2])<8 or a.shape[0]*a.shape[1]>7680*4320:
        raise ValueError("RGB uint8 image required")
    small=cv2.resize(a,(128,128),interpolation=cv2.INTER_AREA)
    parts=[]
    for y in (0,64):
        for x in (0,64):
            h=cv2.calcHist([small[y:y+64,x:x+64]],[0,1,2],None,[8,8,8],[0,256]*3).ravel()
            parts.append(np.sqrt(h/h.sum()))
    d=np.ascontiguousarray(np.concatenate(parts),dtype=np.float32)
    return d/np.linalg.norm(d)

class VisualMemory:
    """Explicitly add authorized images. Stores descriptors + content digest, not pixels."""
    def __init__(self,path,*,max_items=10000):
        if type(max_items) is not int or not 1<=max_items<=50000:raise ValueError("Invalid memory budget")
        import faiss
        self.faiss=faiss;self.max_items=max_items
        self.db=sqlite3.connect(Path(path))
        try:
            self.db.execute("CREATE TABLE IF NOT EXISTS appearance (digest TEXT PRIMARY KEY, descriptor TEXT NOT NULL, vector BLOB NOT NULL)")
            self.db.commit()
            self._reload()
        except Exception:self.db.close();raise
    def _reload(self):
        rows=self.db.execute("SELECT digest,descriptor,vector FROM appearance ORDER BY digest LIMIT ?",(self.max_items+1,)).fetchall()
        if len(rows)>self.max_items:raise ValueError("Memory exceeds budget")
        self.ids=[];vectors=[]
        for digest,kind,blob in rows:
            if kind!=DESCRIPTOR or not isinstance(blob,bytes) or len(blob)!=DIM*4:raise ValueError("Invalid stored descriptor")
            v=np.frombuffer(blob,dtype="<f4")
            if not np.isfinite(v).all() or not np.isclose(np.linalg.norm(v),1,atol=1e-5):raise ValueError("Invalid vector")
            self.ids.append(digest);vectors.append(v)
        self.index=self.faiss.IndexFlatIP(DIM)
        if vectors:self.index.add(np.ascontiguousarray(vectors,dtype=np.float32))
    def add(self,rgb):
        a=np.asarray(rgb);v=describe(a)
        digest=hashlib.sha256(str(a.shape).encode()+b"\0"+np.ascontiguousarray(a).tobytes()).hexdigest()
        with self.db:
            exists=self.db.execute("SELECT 1 FROM appearance WHERE digest=?",(digest,)).fetchone()
            if not exists:
                if self.db.execute("SELECT COUNT(*) FROM appearance").fetchone()[0]>=self.max_items:raise ValueError("Memory budget exceeded")
                self.db.execute("INSERT INTO appearance VALUES (?,?,?)",(digest,DESCRIPTOR,v.astype("<f4").tobytes()))
        self._reload()
        return digest
    def query(self,rgb,k=5):
        if type(k) is not int or not 1<=k<=100:raise ValueError("Invalid result limit")
        self._reload()
        v=describe(rgb)
        if not self.ids:return []
        scores,ids=self.index.search(v.reshape(1,-1),min(k,len(self.ids)))
        return [{"digest":self.ids[int(i)],"appearance_similarity":float(np.clip(s,0,1)),
                 "descriptor":DESCRIPTOR,"semantic_identity_verified":False} for s,i in zip(scores[0],ids[0]) if i>=0]
    def close(self):self.db.close()
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
