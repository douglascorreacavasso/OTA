import unittest
import numpy as np
from ota.illumination_events import compare
class IlluminationTest(unittest.TestCase):
    def test_gain_and_local_deviation(self):
        for seed in range(30):
            a=np.random.default_rng(seed).integers(65,170,(48,64,3),dtype=np.uint8)
            b=np.rint(a*.8).astype(np.uint8)
            b[10:20,20:30]=190
            r=compare(a,b)
            self.assertEqual(r["status"],"global_photometric_change_candidate")
            self.assertLess(max(r["gain_rgb"]),.8)
            self.assertTrue(any(x["box_xyxy"]==[20,10,30,20] for x in r["local_regions"]))
            self.assertFalse(r["lighting_cause_verified"])
    def test_identical_and_dark(self):
        a=np.full((32,32,3),120,np.uint8)
        self.assertEqual(compare(a,a)["status"],"no_large_global_change_candidate")
        self.assertEqual(compare(a*0,a*0)["status"],"insufficient_evidence")
        with self.assertRaises(ValueError):compare(a,a[:10])
