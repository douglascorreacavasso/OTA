import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import faiss
except ImportError:
    faiss=None
from ota.context_memory import ContextMemory
from ota.procedure_observation import summarize

def observation(t):
    return summarize([{"schema":"ota.action-observation.v1","logged_event":{"source":"authorized_input_log","kind":"pointer_click","timestamp_s":t},"status":"localized_change_after_logged_event","target_id":1}])

@unittest.skipIf(faiss is None,"Optional FAISS")
class ContextMemoryTest(unittest.TestCase):
    def test_real_retrieval_reopen_conflict(self):
        a=np.zeros((32,32,3),np.uint8);a[:,:,0]=200
        b=np.zeros_like(a);b[:,:,2]=200
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"context.sqlite"
            with ContextMemory(p) as m:
                accepted=m.experience.record(observation(1),0,decision="accepted")["digest"]
                rejected=m.experience.record(observation(2),0,decision="rejected")["digest"]
                self.assertTrue(m.link(a,accepted,reviewed=True)["inserted"])
                self.assertFalse(m.link(a,accepted,reviewed=True)["inserted"])
                with self.assertRaises(ValueError):m.link(b,rejected,reviewed=True)
                with self.assertRaises(ValueError):m.link(b,accepted,reviewed=False)
            with ContextMemory(p) as m:
                r=m.retrieve(a)
                self.assertEqual(len(r["matches"]),1)
                self.assertEqual(r["matches"][0]["demonstration"],accepted)
                self.assertEqual(r["matches"][0]["status"],"review_conflict")
                self.assertEqual(m.retrieve(b)["matches"],[])
                self.assertFalse(r["execution_authorized"])
