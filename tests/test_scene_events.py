import unittest
import numpy as np
from ota.scene_events import detect
class SceneEventsTest(unittest.TestCase):
    def test_abrupt_and_stable(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            a=rng.integers(0,40,(48,64,3),dtype=np.uint8)
            b=rng.integers(210,255,a.shape,dtype=np.uint8)
            r=detect([(0,a),(.1,a),(.2,b),(.3,b)])
            self.assertEqual(len(r["events"]),1)
            self.assertEqual(r["events"][0]["kind"],"abrupt_transition_candidate")
            self.assertEqual(r["events"][0]["interval_s"],[.1,.2])
            self.assertFalse(r["cut_timestamp_verified"])
    def test_spatial_change(self):
        a=np.zeros((40,60,3),np.uint8);a[:,:30]=255
        b=np.flip(a,axis=1).copy()
        r=detect([(0,a),(1,b)])
        self.assertEqual(r["events"][0]["kind"],"spatial_change_candidate")
    def test_limits(self):
        a=np.zeros((16,16,3),np.uint8)
        self.assertTrue(detect([(0,a),(1,a)],max_frames=1)["truncated"])
        with self.assertRaises(ValueError): detect([(0,a),(0,a)])
        with self.assertRaises(ValueError): detect([(0,a),(1,a[:8])])
        self.assertEqual(detect([])["events"],[])
