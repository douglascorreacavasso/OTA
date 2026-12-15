import unittest
import numpy as np
import cv2
from ota.ui_learning import features,fit,predict,ROLES

def crop(i,seed):
    r=np.random.default_rng(seed)
    a=np.full((48,96,3),230,np.uint8)
    # Deliberately separable visual patterns, not real role ground truth.
    if i==0:cv2.rectangle(a,(6,7),(89,41),(20,20,20),-1)
    if i==1:cv2.rectangle(a,(6,7),(89,41),(20,20,20),2)
    if i==2:cv2.rectangle(a,(6,7),(45,41),(40,40,40),-1)
    if i==3:cv2.circle(a,(48,24),17,(40,40,40),-1)
    return np.clip(a.astype(int)+r.integers(-5,6,a.shape),0,255).astype(np.uint8)

class LearningTests(unittest.TestCase):
    def test_training_heldout_groups_and_abstention(self):
        x=[];y=[];g=[]
        for group in range(5):
            for i in range(4):
                for n in range(3):
                    x.append(features(crop(i,group*100+i*10+n)));y.append(i);g.append(str(group))
        m=fit(x,y,g,["4"],epochs=250)
        self.assertEqual(m["report"]["validation_examples"],12)
        self.assertGreaterEqual(m["report"]["accuracy"],.9)
        self.assertFalse(m["report"]["deployment_approved"])
        for i in range(4):
            self.assertEqual(predict(crop(i,900+i),m,.5)["role_candidate"],ROLES[i])
        self.assertEqual(predict(crop(0,900),m,1)["role_candidate"],"unknown")
        with self.assertRaises(ValueError):fit(x,y,g,["absent"])
    def test_bad_features(self):
        with self.assertRaises(ValueError):features(np.zeros((4,4,3),np.uint8))

if __name__=="__main__":unittest.main()
