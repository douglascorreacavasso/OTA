import unittest
import numpy as np
from ota.ui_components import detect

class UiComponentsTest(unittest.TestCase):
    def test_rectangles(self):
        for seed in range(100):
            rng=np.random.default_rng(seed)
            a=np.zeros((120,200,3),np.uint8)
            x=int(rng.integers(12,35)); y=int(rng.integers(10,25))
            a[y:y+32,x:x+60]=[200,100,50]
            a[70:100,110:180]=[60,200,100]
            r=detect(a)
            self.assertEqual(len(r["regions"]),2)
            for row,expected in zip(r["regions"],[[x,y,x+60,y+32],[110,70,180,100]]):
                self.assertTrue(np.max(np.abs(np.array(row["box_xyxy"])-expected))<=3)
                self.assertIsNone(row["semantic_role"])
    def test_blank_and_invalid(self):
        a=np.zeros((32,32,3),np.uint8)
        self.assertEqual(detect(a)["regions"],[])
        with self.assertRaises(ValueError): detect(a.astype(float))
        with self.assertRaises(ValueError): detect(a,max_regions=0)
    def test_cap(self):
        a=np.zeros((80,100,3),np.uint8)
        a[10:30,10:40]=255; a[45:65,50:80]=255
        r=detect(a,max_regions=1)
        self.assertEqual(len(r["regions"]),1)
        self.assertTrue(r["limit_reached"])
