import unittest
import numpy as np
from ota.digital_events import compare, DigitalEvents

class DigitalEventsTest(unittest.TestCase):
    def test_regions_and_noise(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            a=rng.integers(0,100,(64,80,3),dtype=np.uint8)
            b=a.copy(); b[8:18,12:24]=200; b[0,0]=255
            r=compare(a,b)
            self.assertEqual(r["regions"],[{"box_xyxy":[12,8,24,18],"area_px":120}])
            self.assertIsNone(r["action"])
    def test_sequence_and_copy(self):
        a=np.zeros((10,10,3),np.uint8); s=DigitalEvents()
        self.assertEqual(s.update(a,0)["status"],"baseline")
        a[2:6,2:6]=255
        self.assertEqual(s.update(a,1)["regions"][0]["area_px"],16)
        self.assertEqual(s.update(a,2)["regions"],[])
        with self.assertRaises(ValueError): s.update(a,2)
        with self.assertRaises(ValueError): s.update(a[:5],3)
        self.assertEqual(s.update(a,3)["previous_timestamp_s"],2)
    def test_invalid(self):
        a=np.zeros((4,4,3),np.uint8)
        for kw in ({"threshold":0},{"min_area":0},{"threshold":True}):
            with self.assertRaises(ValueError): compare(a,a,**kw)
        with self.assertRaises(ValueError): compare(a,a.astype(float))
