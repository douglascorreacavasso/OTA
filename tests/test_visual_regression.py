import unittest
import numpy as np
from ota.visual_regression import compare
class VisualRegressionTest(unittest.TestCase):
    def test_local_changes(self):
        for i in range(100):
            x=10+i%20
            a=np.full((64,96,3),100,np.uint8);b=a.copy();b[20:30,x:x+10,0]=180
            r=compare(a,b)
            self.assertEqual(r["regions"][0]["box_xyxy"],[x,20,x+10,30])
            self.assertEqual(r["regions"][0]["changed_pixels"],100)
            self.assertLess(r["ssim_candidate"],1.)
            self.assertFalse(r["defect_verified"])
    def test_identical_and_ignore(self):
        a=np.zeros((64,96,3),np.uint8);b=a.copy();b[20:30,20:30]=255
        mask=np.zeros(a.shape[:2],bool);mask[20:30,20:30]=True
        r=compare(a,b,ignore_mask=mask)
        self.assertEqual(r["changed_fraction"],0.)
        self.assertAlmostEqual(r["ssim_candidate"],1.)
        self.assertEqual(r["regions"],[])
    def test_invalid(self):
        a=np.zeros((32,32,3),np.uint8)
        with self.assertRaises(ValueError):compare(a,a[:10])
        with self.assertRaises(ValueError):compare(a,a,ignore_mask=np.ones((32,32),bool))
