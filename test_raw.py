import unittest
import cv2 as cv
import numpy as np
from raw_series import linear, measure
from visible_auto import estimate
from hdr_series import accumulate, focus
from mosaic import feather


class BayerSample:
    raw_pattern=np.array([[0,1],[3,2]])
    raw_image_visible=np.tile(np.array([[210,110],[110,210]],'uint16'),(100,100))
    black_level_per_channel=[10]*4
    camera_white_level_per_channel=[3827]*4
    white_level=4095


class ImagingTests(unittest.TestCase):
    def test_photosite(self):
        raw=BayerSample()
        raw.raw_image_visible=raw.raw_image_visible.copy()
        raw.raw_image_visible[0,0]=4095
        raw.raw_image_visible[0,1]=3900
        info=measure(raw)
        self.assertEqual(sum(r[8] for r in info),2)
        self.assertEqual(sum(r[9] for r in info),1)
        a=linear(raw,info)
        self.assertEqual(a.shape,(200,200))
        self.assertEqual(a[0,1],65535)
        self.assertEqual(a[4,4],a[4,5])

    def test_exposure(self):
        n=np.zeros(2,'f')
        d=n.copy()
        accumulate(n,d,np.array([12,10]),.5,np.ones(2))
        accumulate(n,d,np.array([24,65535]),1,np.array([1,0]))
        np.testing.assert_allclose(n/d,[24,20])

    def test_focus(self):
        a=np.random.default_rng(23).uniform(10,250,(720,960)).astype('f')
        self.assertGreater(focus(a).mean(),focus(cv.GaussianBlur(a,(0,0),6)).mean())

    def test_coverage(self):
        m=np.ones((100,100),'uint8')
        m[:10]=0
        weights=feather(m)
        self.assertEqual(weights[0,2],0)
        self.assertGreater(weights[90,2],weights[11,2])

    def test_reject_blank(self):
        with self.assertRaises(ValueError):
            estimate(np.zeros((400,400,3),'uint8'),np.zeros((400,400),'uint8'))
