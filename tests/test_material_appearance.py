import unittest
import numpy as np
from ota.material_appearance import inspect, compare

class TestMaterial(unittest.TestCase):
    def test_direction_and_detail(self):
        y,x=np.indices((128,128)); mask=(x-64)**2+(y-64)**2<48**2
        a=np.zeros((128,128,3),np.uint8); b=a.copy()
        a[mask]=np.repeat((140+60*np.sin(y[mask]/2))[:,None],3,axis=1).astype(np.uint8)
        b[mask]=np.repeat((140+60*np.sin(x[mask]/2))[:,None],3,axis=1).astype(np.uint8)
        r,_=inspect(a,(12,12,104,104),sphere=True); s,_=inspect(b,(12,12,104,104),sphere=True)
        self.assertGreater(compare(r,s)['orientation_l1'],.5)
        self.assertEqual(compare(r,r)['band_relative_error'],0)
