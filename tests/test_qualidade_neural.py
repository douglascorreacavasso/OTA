import tempfile
import unittest
from pathlib import Path
import numpy as np
from ota import qualidade_neural as N
from ota.pipeline3d import process_frame,export_frame

class QualityNeuralTests(unittest.TestCase):
    def setup_frame(self):
        rgb=np.full((32,40,3),128,np.uint8)
        dep=np.full(rgb.shape[:2],2.,np.float32)
        dep[5:8,5:8]=np.nan
        dep[15:24,15:24]=2.12
        return rgb,dep

    def test_opt_in_original_geometry_and_export(self):
        rgb,dep=self.setup_frame()
        a=process_frame(rgb,source='photo',depth=dep)
        b=process_frame(rgb,source='photo',depth=dep,neural_quality=True)
        self.assertNotIn('neural_advisory',a['quality'])
        np.testing.assert_equal(a['depth'],b['depth'])
        np.testing.assert_equal(a['quality']['usable'],b['quality']['usable'])
        self.assertEqual(a['graph'],b['graph'])
        card=b['quality']['neural_advisory']
        self.assertEqual(card['status'],'experimental_synthetic')
        self.assertFalse((card['suspect']&~b['quality']['usable']).any())
        self.assertGreater(card['count'],0)
        self.assertEqual(card['count'],int(card['suspect'].sum()))
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'export'
            summary=export_frame(rgb,b,folder)
            self.assertTrue((folder/'qualidade_neural_experimental.png').exists())
            self.assertEqual(summary['quality']['neural_advisory']['count'],card['count'])

    def test_missing_and_invalid_weights(self):
        rgb,dep=self.setup_frame()
        usable=np.isfinite(dep)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'weights.json'
            for contents in (None,'not json','[]','{"schema":"ota.depth-quality-mlp/1"}'):
                if contents is not None:p.write_text(contents)
                out=N.advise(rgb,dep,usable,model_path=p)
                self.assertEqual(out['status'],'fallback_model_unavailable')
                self.assertFalse(out['suspect'].any())

    def test_no_metric_depth_no_advisory(self):
        rgb,_=self.setup_frame()
        r=process_frame(rgb,source='photo',neural_quality=True)
        self.assertIsNone(r['quality'])
