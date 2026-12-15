import shutil
import unittest
import cv2
import numpy as np
from ota.screen_ocr import read_words

class ScreenOCR(unittest.TestCase):
    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract unavailable")
    def test_rendered_text(self):
        for scale in (1.5,2.,2.5):
            a=np.full((140,650,3),255,np.uint8)
            cv2.putText(a,"SAVE FILE",(20,90),cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
            r=read_words(a,"eng")
            self.assertEqual(" ".join(w["text"] for w in r["words"]),"SAVE FILE")
            self.assertTrue(all(w["bbox_px"][2]>0 for w in r["words"]))
    def test_invalid(self):
        with self.assertRaises(ValueError):read_words(np.zeros((32,32,3),np.uint8),"eng --bad")

if __name__=="__main__":unittest.main()
