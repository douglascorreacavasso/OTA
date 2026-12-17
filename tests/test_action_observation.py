import unittest
import numpy as np
from ota.digital_events import DigitalEvents
from ota.ui_tracking import UITracker
from ota.action_observation import correlate

class ActionTest(unittest.TestCase):
    def test_integration(self):
        for seed in range(100):
            x=int(np.random.default_rng(seed).integers(10,40))
            a=np.zeros((120,200,3),np.uint8);a[20:60,x:x+60]=150
            b=a.copy();b[25:55,x+5:x+55]=250
            tracker=UITracker();events=DigitalEvents()
            before=tracker.observe(a,0);events.update(a,0)
            after=tracker.observe(b,.2);changes=events.update(b,.2)
            event={"source":"authorized_input_log","kind":"pointer_click","position_px":[x+20,40],"timestamp_s":.1}
            r=correlate(before,after,changes,event)
            self.assertEqual(r["status"],"localized_change_after_logged_event")
            self.assertEqual(r["target_id"],before["tracks"][0]["track_id"])
            self.assertFalse(r["causality_verified"])
    def test_no_confirmation(self):
        a=np.zeros((120,200,3),np.uint8);s=UITracker();d=DigitalEvents()
        p=s.observe(a,0);d.update(a,0);q=s.observe(a,2);c=d.update(a,2)
        e={"source":"authorized_input_log","kind":"pointer_click","position_px":[10,10],"timestamp_s":.1}
        self.assertEqual(correlate(p,q,c,e)["status"],"no_timely_visual_confirmation")
        with self.assertRaises(ValueError): correlate(p,q,c,{**e,"source":"inferred"})
        with self.assertRaises(ValueError): correlate(p,q,{**c,"previous_timestamp_s":1},e)
