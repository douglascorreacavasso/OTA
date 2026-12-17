import unittest
import numpy as np
from ota.screen_capture import observe,validate

class ScreenCaptureTests(unittest.TestCase):
    def test_bounded_capture_and_change_coordinates(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                rng=np.random.default_rng(seed)
                a=np.zeros((64,80,3),np.uint8)
                b=a.copy();x,y=map(int,rng.integers(0,40,2));b[y:y+8,x:x+8]=255
                images=iter([a,b,b]);seen=[]; sleeps=[]
                def grab(box):
                    seen.append(box);return next(images)
                stamps=iter([10.,10.1,10.6,11.1])
                r=observe((20,30,100,94),3,.5,capture=grab,clock=lambda:next(stamps),sleep=sleeps.append)
                self.assertEqual(seen,[(20,30,100,94)]*3)
                self.assertEqual(sleeps,[.5,.5])
                self.assertFalse(r["pixels_saved"])
                self.assertEqual(r["transitions"][0]["regions"][0]["bbox_px"],[x,y,8,8])
                self.assertEqual(r["transitions"][1]["regions"],[])
    def test_bad_settings_or_backend(self):
        for box,n,dt in [((0,0,0,40),3,.5),((0,0,100,100),301,.5),((0,0,100,100),2,0)]:
            with self.assertRaises(ValueError):validate(box,n,dt)
        with self.assertRaises(ValueError):
            observe((0,0,40,40),2,.5,capture=lambda b:np.zeros((20,20,3),np.uint8))

if __name__=="__main__":unittest.main()
