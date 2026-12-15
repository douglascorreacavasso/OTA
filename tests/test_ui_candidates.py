import unittest
import shutil
import cv2
import numpy as np
from ota.ui_candidates import candidates
from ota.screen_ocr import read_words

class UiTests(unittest.TestCase):
    def test_50_rectangles_and_label(self):
        for seed in range(50):
            with self.subTest(seed=seed):
                rng=np.random.default_rng(seed)
                a=np.full((220,380,3),240,np.uint8)
                x,y=map(int,rng.integers(10,50,2))
                cv2.rectangle(a,(x,y),(x+150,y+70),(10,10,10),2)
                r=candidates(a,[dict(text="SAVE",bbox_px=[x+20,y+20,50,20])])
                self.assertTrue(any(q["label_words"]==["SAVE"] for q in r["elements"]),r)
                self.assertFalse(r["interaction_verified"])
    def test_nested_and_blank(self):
        a=np.full((300,400,3),255,np.uint8)
        self.assertEqual(candidates(a,[])["elements"],[])
        cv2.rectangle(a,(20,20),(350,250),(0,0,0),2)
        cv2.rectangle(a,(70,70),(200,140),(0,0,0),2)
        r=candidates(a,[dict(text="OK",bbox_px=[90,90,40,20])])
        self.assertTrue(any(q["parent_id"] is not None and q["label_words"]==["OK"] for q in r["elements"]),r)
    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract unavailable")
    def test_real_ocr(self):
        a=np.full((220,450,3),255,np.uint8)
        cv2.rectangle(a,(30,30),(380,160),(0,0,0),2)
        cv2.putText(a,"SAVE",(65,105),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),3,cv2.LINE_AA)
        r=candidates(a,read_words(a)["words"])
        self.assertTrue(any("SAVE" in q["label_words"] for q in r["elements"]),r)

if __name__=="__main__":unittest.main()
