import unittest
from ota.procedure_observation import summarize

def event(t,kind="pointer_click",status="localized_change_after_logged_event"):
    return {"schema":"ota.action-observation.v1","logged_event":{"source":"authorized_input_log","kind":kind,"timestamp_s":t,"position_px":[1,2]},"status":status,"target_id":1}

class ProcedureTest(unittest.TestCase):
    def test_repeated_sessions(self):
        for i in range(100):
            t=i*10
            r=summarize([event(t),event(t+.5,"pointer_move"),event(t+5),event(t+5.5,"pointer_move")])
            self.assertEqual(r["event_count"],4)
            self.assertEqual(len(r["sessions"]),2)
            self.assertEqual(r["structural_patterns"][0]["occurrences"],2)
            self.assertEqual(len(r["sessions"][0]["steps"][0]["evidence_sha256"]),64)
            self.assertFalse(r["execution_authorized"])
    def test_negative_evidence(self):
        r=summarize([event(0,status="no_timely_visual_confirmation")])
        self.assertEqual(r["sessions"][0]["steps"][0]["visual_status"],"no_timely_visual_confirmation")
        self.assertFalse(r["semantic_equivalence_verified"])
    def test_validation(self):
        with self.assertRaises(ValueError): summarize([event(1),event(1)])
        with self.assertRaises(ValueError): summarize([event(0),event(1)],max_events=1)
        self.assertEqual(summarize([])["event_count"],0)
