import tempfile
from pathlib import Path
import unittest
import cv2
import numpy as np
from ota.screen_timeline import build

class TimelineTests(unittest.TestCase):
    def test_sequence_hashes_and_no_duplicate_ocr(self):
        with tempfile.TemporaryDirectory() as d:
            paths=[];calls=[]
            for i,v in enumerate((0,255,255)):
                a=np.zeros((64,64,3),np.uint8);a[8:24,8:24]=v
                p=Path(d)/f"{i}.png";self.assertTrue(cv2.imwrite(str(p),a));paths.append(p)
            def reader(image,language):
                calls.append(language)
                return {"words":[dict(text="ON" if image[10,10,0] else "OFF",bbox_px=[8,8,16,16])]}
            r=build(paths,reader=reader)
            self.assertEqual(calls,["eng"]*3)
            self.assertEqual(r["frames"][1]["sha256"],r["frames"][2]["sha256"])
            self.assertNotEqual(r["frames"][0]["sha256"],r["frames"][1]["sha256"])
            self.assertEqual(r["transitions"][0]["events"][0]["after"],"ON")
            self.assertEqual(r["transitions"][1]["events"],[])
            self.assertFalse(r["pixels_saved"])
    def test_missing_or_short_sequence(self):
        with self.assertRaises(ValueError):build([])
        with self.assertRaises(ValueError):build(["missing.png","missing2.png"])

if __name__=="__main__":unittest.main()
