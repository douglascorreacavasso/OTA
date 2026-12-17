import json
import tempfile
import unittest
from pathlib import Path
import cv2
import numpy as np
from ota.ui_candidates import inspect
from ota.ui_learning import ROLES,read_examples

def model():
    return dict(feature_version=1,roles=list(ROLES),w=np.zeros((513,32)).tolist(),b=[0]*32,
                v=np.zeros((32,4)).tolist(),c=[5.,0.,0.,0.])

class IntegratedLearning(unittest.TestCase):
    def test_candidate_only_opt_in(self):
        a=np.full((200,300,3),255,np.uint8);cv2.rectangle(a,(20,20),(250,140),(0,0,0),2)
        reader=lambda img,language:{"words":[]}
        plain=inspect(a,reader=reader)
        self.assertTrue(plain["elements"])
        self.assertNotIn("visual_role",plain["elements"][0])
        r=inspect(a,reader=reader,model=model())
        self.assertTrue(all(q["visual_role"]["role_candidate"]=="button" for q in r["elements"]))
        self.assertTrue(all(not q["visual_role"]["interaction_verified"] for q in r["elements"]))
        self.assertFalse(r["interaction_verified"])
        self.assertTrue(all(q["visual_role"]["role_candidate"]=="unknown" for q in inspect(a,reader=reader,model=model(),role_threshold=1)["elements"]))
        with self.assertRaises(ValueError):inspect(np.full_like(a,255),reader=reader,model={})
    def test_same_pixels_different_encoding(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rows=[]
            for i in range(8):
                a=np.full((24,24,3),i if i<7 else 0,np.uint8)
                p=root/f"{i}.{'bmp' if i==7 else 'png'}"
                self.assertTrue(cv2.imwrite(str(p),a))
                rows.append(dict(image=p.name,role=ROLES[i%4],verified=True,group=str(i//4)))
            manifest=root/"examples.json";manifest.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ValueError,"Duplicate decoded pixels"):read_examples(manifest)

if __name__=="__main__":unittest.main()
