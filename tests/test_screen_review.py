import unittest
import tempfile
from pathlib import Path
import numpy as np
import cv2
from ota.screen_review import compare, review_video

class ScreenReview(unittest.TestCase):
    def test_100_changes_and_noise(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                rng=np.random.default_rng(seed)
                a=rng.integers(40,170,(96,128,3),dtype=np.uint8)
                b=(a.astype(np.int16)+rng.integers(-5,6,a.shape)).astype(np.uint8)
                self.assertEqual(compare(a,b)["regions"],[])
                x,y=int(rng.integers(0,105)),int(rng.integers(0,75))
                b[y:y+12,x:x+15]=255
                r=compare(a,b)
                self.assertEqual(r["regions"],[dict(bbox_px=[x,y,15,12],changed_pixels=180)])
                self.assertEqual(int(r["mask"].sum()),180)
    def test_invalid_and_small(self):
        a=np.zeros((32,32,3),np.uint8); b=a.copy();b[4,4]=255
        self.assertEqual(compare(a,b)["regions"],[])
        with self.assertRaises(ValueError):compare(a,b[:20])
        with self.assertRaises(ValueError):compare(a,b,0)
    def test_local_video(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"frames.avi"
            w=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*"MJPG"),10,(128,96))
            self.assertTrue(w.isOpened())
            for i in range(4):
                a=np.zeros((96,128,3),np.uint8)
                if i>=2:a[30:60,40:80]=255
                w.write(a)
            w.release()
            r=review_video(path)
            self.assertEqual(r["compared_frames"],3)
            self.assertEqual(len(r["transitions"][0]["regions"]),0)
            self.assertGreater(r["transitions"][1]["changed_fraction"],.08)
            self.assertEqual(len(r["transitions"][2]["regions"]),0)

if __name__=="__main__": unittest.main()
