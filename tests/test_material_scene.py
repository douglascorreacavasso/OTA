import unittest
import numpy as np
from ota.cena3d import analyze_frame
from vision_common.material import MATERIALS
class MaterialScene(unittest.TestCase):
    def test_scene_keeps_geometry_and_opt_in_label(self):
        a=np.full((64,64,3),120,np.uint8)
        score=np.tile(np.arange(64,dtype=np.float32),(64,1))
        m=dict(feature_version=1,materials=list(MATERIALS),w=np.zeros((537,32)).tolist(),b=[0]*32,v=np.zeros((32,4)).tolist(),c=[5,0,0,0])
        plain=analyze_frame(a,source="photo",near_score=score)
        r=analyze_frame(a,source="photo",near_score=score,material_model=m)
        self.assertTrue(r["regions"])
        self.assertNotIn("material_appearance",plain["regions"][0])
        self.assertEqual(r["regions"][0]["material_appearance"]["material_candidate"],"paper")
        self.assertFalse(r["regions"][0]["material_appearance"]["composition_verified"])
        self.assertEqual(plain["regions"][0]["bbox_px"],r["regions"][0]["bbox_px"])
        np.testing.assert_array_equal(plain["scene_mask"],r["scene_mask"])
if __name__=="__main__":unittest.main()
