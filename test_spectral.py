import unittest
import numpy as np

from sampling_test import drizzle
from scale_search import response
from ir_audit import neighbors,bridge
from restore_test import wiener
from spectral import predict,comparison
from stress import crossing


class SpectralTests(unittest.TestCase):
    def test_drizzle_preserves_constant(self):
        a=np.ones((32,32),'f')*13
        v,w=drizzle([a]*4,[(0,0),(0,.5),(.5,0),(.5,.5)])
        self.assertTrue((w[:-1,:-1]>0).all())
        np.testing.assert_allclose(v[w>0],13)

    def test_inverse(self):
        a=np.ones((90,105),'f')
        np.testing.assert_allclose(wiener(a,2),1,atol=.00001)

    def test_two_flanks(self):
        a=np.ones((1020,1020),'f')
        a[510]=.8
        self.assertGreater(response(a,3,1)[480,480],.18)
        a[510:]=.8
        self.assertLess(response(a,3,1).max(),.001)

    def test_link(self):
        a=np.array([10.,50,58,50])
        b=a+[60,0,60,0]
        self.assertTrue(neighbors(a,b))
        self.assertFalse(neighbors(a,b+[0,10,0,10]))
        im=np.ones((160,160),'f')*100
        im[48:53,:]=80
        self.assertEqual(bridge(im,a,b,6)[2],1)
        self.assertEqual(bridge(im*0+100,a,b,6)[2],0)

    def test_no_support_no_warp(self):
        self.assertAlmostEqual(float(predict(np.zeros((1,2)),np.ones((12,2))*3000,np.ones((12,2))).max()),0)

    def test_exclude_dark(self):
        a=np.zeros((128,128),'uint8')
        masks,bad,_=comparison(np.stack([a]*3,2),a,5)
        self.assertTrue(bad.all())
        for m in masks:
            self.assertFalse(m.any())

    def test_crossing(self):
        a=np.array([156.,180,204,180])
        gray=np.full((144,144),90,'uint8')
        ir=np.ones((360,360),'f')*100
        ir[178:183,:]=70
        self.assertFalse(crossing(a,9,gray,ir))
        gray[:,66:]=150
        self.assertTrue(crossing(a,9,gray,ir))
        self.assertFalse(crossing(a,9,gray,ir*0+100))
