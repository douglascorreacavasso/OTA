import hashlib
import tempfile
import unittest
from pathlib import Path
from ota.procedure_observation import summarize
from ota.experience_store import ExperienceStore
def report(i):
    return summarize([{"schema":"ota.action-observation.v1","logged_event":{"source":"authorized_input_log","kind":"pointer_click","timestamp_s":i+1},"status":"localized_change_after_logged_event","target_id":1}])
class ExperienceTest(unittest.TestCase):
    def test_persistence_conflict_and_dedup(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"experience.sqlite"
            with ExperienceStore(p) as s:
                for i in range(30):
                    self.assertTrue(s.record(report(i),0,decision="accepted")["inserted"])
                    self.assertFalse(s.record(report(i),0,decision="accepted")["inserted"])
                s.record(report(31),0,decision="rejected")
                with self.assertRaises(ValueError):s.record(report(0),0,decision="rejected")
            with ExperienceStore(p) as s:
                r=s.patterns()
                self.assertEqual(r["patterns"][0]["accepted"],30)
                self.assertEqual(r["patterns"][0]["rejected"],1)
                self.assertEqual(r["patterns"][0]["status"],"review_conflict")
                self.assertFalse(r["neural_training_performed"])
    def test_limits(self):
        with tempfile.TemporaryDirectory() as d:
            with ExperienceStore(Path(d)/"x",max_sessions=1) as s:
                s.record(report(0),0,decision="accepted")
                with self.assertRaises(ValueError):s.record(report(1),0,decision="accepted")
                with self.assertRaises(ValueError):s.record(report(0),0,decision="automatic")
                self.assertEqual(s.patterns()["patterns"],[])
