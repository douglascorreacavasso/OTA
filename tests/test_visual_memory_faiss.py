import tempfile
import unittest
from pathlib import Path
import numpy as np
try:
    import faiss
except ImportError:
    faiss=None
from ota.visual_memory import VisualMemory,describe
class DescriptorTest(unittest.TestCase):
    def test_descriptor(self):
        a=np.zeros((32,32,3),np.uint8)
        self.assertAlmostEqual(float(np.linalg.norm(describe(a))),1.,places=6)
        with self.assertRaises(ValueError):describe(a.astype(float))
@unittest.skipIf(faiss is None,"Optional FAISS dependency")
class MemoryTest(unittest.TestCase):
    def test_real_index_persistence(self):
        a=np.zeros((32,32,3),np.uint8);a[:,:,0]=200
        b=np.zeros_like(a);b[:,:,2]=200
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"memory.sqlite"
            with VisualMemory(p,max_items=2) as m:
                self.assertEqual(m.query(a),[])
                x=m.add(a);y=m.add(b)
                self.assertEqual(m.add(a),x)
                self.assertEqual(m.query(a)[0]["digest"],x)
                with self.assertRaises(ValueError):m.add(np.zeros_like(a))
            with VisualMemory(p,max_items=2) as m:
                self.assertEqual(m.query(b)[0]["digest"],y)
                self.assertGreater(m.query(b)[0]["appearance_similarity"],.99)
                self.assertFalse(m.query(b)[0]["semantic_identity_verified"])
