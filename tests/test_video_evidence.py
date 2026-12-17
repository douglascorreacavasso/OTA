import unittest
import numpy as np
from ota.video_evidence import select

class VideoEvidenceTest(unittest.TestCase):
    def test_temporal_coverage_and_quality(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            a=np.full((48,64,3),100,np.uint8)
            b=rng.integers(20,230,a.shape,dtype=np.uint8)
            r=select([(0,a),(.5,b),(2,a),(2.5,b),(4,a)],window_s=2)
            self.assertEqual([x["sample_index"] for x in r["selected"]],[1,3,4])
            self.assertEqual(r["processed_samples"],5)
            self.assertFalse(r["semantic_relevance_verified"])
    def test_budgets(self):
        a=np.zeros((16,16,3),np.uint8)
        r=select(((i,a) for i in range(10)),max_frames=3)
        self.assertTrue(r["truncated"]);self.assertEqual(r["processed_samples"],3)
        r=select(((i,a) for i in range(10)),window_s=1,max_selected=2)
        self.assertEqual(len(r["selected"]),2);self.assertTrue(r["truncated"])
    def test_validation(self):
        a=np.zeros((16,16,3),np.uint8)
        with self.assertRaises(ValueError): select([(0,a),(0,a)])
        with self.assertRaises(ValueError): select([(0,a.astype(float))])
        self.assertEqual(select([])["selected"],[])
