import unittest
import numpy as np
from ota.ui_relations import build,render
from ota.ui_components import detect
class RelationsTest(unittest.TestCase):
    def test_relations(self):
        for i in range(100):
            x=i%10
            r=build({"schema":"ota.ui-regions.v1","regions":[{"box_xyxy":[x,0,x+80,80]},{"box_xyxy":[x+10,10,x+30,30]},{"box_xyxy":[x+100,10,x+120,30]}]})
            edges={(e["source"],e["target"],e["relation"]) for e in r["edges"]}
            self.assertIn((1,2,"box_contains"),edges)
            self.assertIn((2,3,"center_y_aligned"),edges)
            self.assertIn((1,3,"left_of"),edges)
            self.assertFalse(r["semantic_hierarchy_verified"])
    def test_real_detection_and_overlay(self):
        a=np.zeros((120,200,3),np.uint8);a[20:50,20:70]=255;a[20:50,110:160]=255
        r=build(detect(a))
        self.assertEqual(len(r["nodes"]),2)
        self.assertTrue(any(e["relation"]=="left_of" for e in r["edges"]))
        self.assertFalse(np.array_equal(a,render(a,r)))
    def test_ids_and_limits(self):
        r={"schema":"ota.ui-tracks.v1","tracks":[{"track_id":9,"box_xyxy":[1,1,10,10]}]}
        self.assertEqual(build(r)["nodes"][0]["id"],9)
        with self.assertRaises(ValueError):build({**r,"tracks":r["tracks"]*2})
        with self.assertRaises(ValueError):build({**r,"tracks":[{"track_id":2,"box_xyxy":[0,0,0,0]}]})
