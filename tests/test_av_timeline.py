import unittest
from ota.av_timeline import align

def scene(a,b):
    return {"schema":"ota.scene-events.v1","events":[{"kind":"abrupt_transition_candidate","interval_s":[a,b]}]}
def speech(*rows):
    return {"schema":"perception.transcript.v1","segments":[{"start_s":a,"end_s":b,"text":t} for a,b,t in rows]}
class TimelineTest(unittest.TestCase):
    def test_offsets(self):
        for i in range(100):
            r=align(scene(2,3),speech((1,2.5,"fala "+str(i)),(8,9,"outra")),audio_offset_s=1)
            self.assertEqual(r["visual_events"][0]["speech_candidates"],[{"segment_index":0,"overlap_s":1.}])
            self.assertEqual(r["unlinked_speech_indices"],[1])
            self.assertFalse(r["causality_verified"])
    def test_boundary_and_empty(self):
        r=align(scene(2,3),speech((0,2,"antes"),(3,4,"depois")))
        self.assertEqual(r["visual_events"][0]["status"],"no_overlapping_speech")
        self.assertEqual(align(scene(2,3),speech())["speech"],[])
    def test_invalid(self):
        with self.assertRaises(ValueError):align(scene(2,3),speech((1,0,"x")))
        with self.assertRaises(ValueError):align(scene(2,3),speech((1,2,"x")),max_items=1)
        with self.assertRaises(ValueError):align(scene(2,3),speech((2,3,"a"),(0,1,"b")))
