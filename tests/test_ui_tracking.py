import unittest
import numpy as np
from ota.ui_tracking import UITracker

def report(*boxes):
    return {"schema":"ota.ui-regions.v1","size_px":[200,120],"regions":[{"box_xyxy":list(b)} for b in boxes]}

class TrackingTest(unittest.TestCase):
    def test_shift(self):
        for seed in range(100):
            rng=np.random.default_rng(seed); x=int(rng.integers(10,30))
            s=UITracker(gate_px=25)
            a=s.update(report((x,10,x+20,30),(120,50,140,70)),0)["tracks"]
            b=s.update(report((125,50,145,70),(x+5,10,x+25,30)),.2)["tracks"]
            self.assertEqual([r["track_id"] for r in b],[a[1]["track_id"],a[0]["track_id"]])
            self.assertEqual(b[1]["center_delta_px"],[5,0])
            self.assertIsNone(b[1]["action"])
    def test_ambiguous(self):
        s=UITracker();s.update(report((10,10,30,30),(30,10,50,30)),0)
        r=s.update(report((20,10,40,30)),.2)
        self.assertEqual(r["tracks"][0]["status"],"ambiguous_new")
        self.assertEqual(r["not_observed_ids"],[1,2])
    def test_gap_and_validation(self):
        s=UITracker();s.update(report((10,10,30,30)),0)
        self.assertEqual(s.update(report(),.2)["not_observed_ids"],[1])
        self.assertEqual(s.update(report((10,10,30,30)),.5)["tracks"][0]["track_id"],1)
        self.assertEqual(s.update(report((10,10,30,30)),2)["tracks"][0]["track_id"],2)
        with self.assertRaises(ValueError): s.update(report(),2)
        with self.assertRaises(ValueError): s.update(report((-1,0,10,10)),3)
    def test_real_detector(self):
        a=np.zeros((120,200,3),np.uint8);a[20:50,20:70]=255
        b=np.zeros_like(a);b[20:50,25:75]=255
        s=UITracker();first=s.observe(a,0)["tracks"]; second=s.observe(b,.2)["tracks"]
        self.assertEqual(len(first),1);self.assertEqual(len(second),1)
        self.assertEqual(first[0]["track_id"],second[0]["track_id"])
