import unittest
import numpy as np
from ota.texture_reference import describe,match
class TextureReferenceTest(unittest.TestCase):
    def test_reference_retrieval(self):
        for seed in range(20):
            a=np.random.default_rng(seed).integers(0,255,(64,64,3),dtype=np.uint8)
            b=np.full_like(a,110)
            r=match(a,{"smooth":b,"sample":a})
            self.assertEqual(r["matches"][0]["reference_label"],"sample")
            self.assertEqual(r["matches"][0]["descriptor_distance"],0)
            self.assertFalse(r["material_identity_verified"])
    def test_orientation_and_validation(self):
        a=np.zeros((64,64,3),np.uint8);a[:,::4]=255
        self.assertTrue(np.isfinite(describe(a)).all())
        self.assertGreater(np.linalg.norm(describe(a)-describe(a.transpose(1,0,2))),0)
        with self.assertRaises(ValueError):describe(a[:10])
        with self.assertRaises(ValueError):match(a,{})
