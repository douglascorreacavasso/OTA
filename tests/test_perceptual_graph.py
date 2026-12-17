import json
import unittest
from ota.ui_relations import build as relations
from ota.perceptual_graph import build,export,related
class GraphTest(unittest.TestCase):
    def test_scoped_ids_and_search(self):
        for i in range(30):
            r=relations({"schema":"ota.ui-regions.v1","regions":[{"box_xyxy":[1,1,20,20]},{"box_xyxy":[30+i,1,50+i,20]}]})
            g=build([{"timestamp_s":0,"report":r},{"timestamp_s":1,"report":r}])
            e=export(g)
            self.assertEqual(len(e["nodes"]),6)
            self.assertEqual(e["connected_components"],2)
            self.assertTrue(any(n["id"]=="frame:0:region:2" for n in related(g,"frame:0:region:1")))
            self.assertFalse(any(n["id"].startswith("frame:1") for n in related(g,"frame:0:region:1")))
            self.assertFalse(e["semantic_identity_verified"])
            json.dumps(e,allow_nan=False)
    def test_budget(self):
        r=relations({"schema":"ota.ui-regions.v1","regions":[{"box_xyxy":[1,1,20,20]}]})
        a={"timestamp_s":0,"report":r}
        with self.assertRaises(ValueError):build([a,a])
        with self.assertRaises(ValueError):build([a],max_nodes=1)
        with self.assertRaises(ValueError):build([{"timestamp_s":0,"report":{**r,"edges":[{"source":1,"target":2,"relation":"left_of"}]}}])
