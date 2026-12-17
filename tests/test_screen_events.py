import unittest
import shutil
import cv2
import numpy as np
from ota.screen_events import events
from ota.screen_ocr import read_words

class Events(unittest.TestCase):
    def test_100_supported_replacements_and_abstentions(self):
        for seed in range(100):
            with self.subTest(seed=seed):
                rng=np.random.default_rng(seed)
                a=np.zeros((80,160,3),np.uint8);b=a.copy()
                x,y=map(int,rng.integers(2,50,2))
                box=[x,y,20,15]
                b[y:y+15,x:x+20]=255
                old=[dict(text="OLD",bbox_px=box)]
                new=[dict(text="NEW",bbox_px=box)]
                r=events(a,b,old,new)
                self.assertEqual([v["kind"] for v in r["events"]],["text_replacement_candidate"])
                self.assertEqual(events(a,a,old,new)["events"],[])
                self.assertEqual(events(a,b,old,[])["events"][0]["kind"],"text_no_longer_detected")
                self.assertEqual(events(a,b,[],new)["events"][0]["kind"],"text_newly_detected")
                self.assertEqual(events(a,b,old,old)["events"],[])
    @unittest.skipUnless(shutil.which("tesseract"),"Tesseract unavailable")
    def test_real_ocr_text_replacement(self):
        a=np.full((120,500,3),255,np.uint8);b=a.copy()
        for img,word in [(a,"SAVE"),(b,"OPEN")]:
            cv2.putText(img,word,(20,80),cv2.FONT_HERSHEY_SIMPLEX,2,(0,0,0),3,cv2.LINE_AA)
        r=events(a,b,read_words(a)["words"],read_words(b)["words"])
        self.assertTrue(any(x.get("before")=="SAVE" and x.get("after")=="OPEN" for x in r["events"]),r)
    def test_invalid_box(self):
        a=np.zeros((32,32,3),np.uint8)
        with self.assertRaises(ValueError):events(a,a,[dict(text="bad",bbox_px=[-1,0,5,5])],[])

if __name__=="__main__":unittest.main()
