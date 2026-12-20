import unittest

import numpy as np

from blind_controls import aggregate, locations, trough


class BlindControlsTests(unittest.TestCase):
    def test_fwhm(self):
        for w in (4, 16):
            model = trough((120,120),[36,60,84,60],w)
            self.assertAlmostEqual(model[60,60],1)
            self.assertAlmostEqual(model[60+w//2,60],.5,places=6)
            self.assertLess(model[60,110],1e-6)

    def test_sites(self):
        valid = np.ones((700,700),bool)
        centers = np.array([[300,300],[390,315]])
        sites = np.array(locations(valid,centers,0,24,1701))
        np.testing.assert_array_equal(sites,locations(valid,centers,0,24,1701))
        self.assertGreaterEqual(np.linalg.norm(sites[:,None]-centers,axis=-1).min(),80)
        with self.assertRaises(ValueError):
            locations(~valid,centers,0,1,1701)

    def test_paired(self):
        sham = [dict(id='a',hit=1),dict(id='a',hit=0)]
        cases = [dict(id='a',width_px=4,depth_pct=3,before=b,after=a)
                 for b,a in [(1,1),(0,1),(1,0),(0,0)]]
        by_id, levels = aggregate(sham,cases)
        self.assertEqual(by_id[0]['sham_hits'],1)
        self.assertEqual(levels[0]['gained'],1)
        self.assertEqual(levels[0]['lost'],1)
        self.assertEqual(levels[0]['present_after'],2)
