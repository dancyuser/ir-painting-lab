import unittest

import cv2 as cv
import numpy as np

from resample_mosaic import Bank, crop_grid, plans


class ResamplingTests(unittest.TestCase):
    def test_stratification(self):
        groups = {'tileA':['a','b','c'], 'general':['d','e'], 'solo':['f']}
        draws = plans(groups, ['tileA'], n=8, seed=5)
        self.assertEqual(draws, plans(groups, ['tileA'], n=8, seed=5))
        for label, draw in draws.items():
            if label.startswith('boot_'):
                for ids in groups.values():
                    self.assertEqual(sum(draw[k] for k in ids),len(ids))
        self.assertEqual(draws['drop_solo']['f'],0)
        self.assertEqual(sum(draws['drop_tileA'].values()),3)
        self.assertEqual(sum(draws['omit_a'].values()),5)
        self.assertNotIn('omit_f',draws)

    def test_grid(self):
        a = np.random.default_rng(2).random((36,48)).astype('f')
        b = cv.resize(a,(633,507))
        for x,y in ((0,0),(117,29),(533,407)):
            np.testing.assert_allclose(crop_grid(a,x,y,100,100,(633,507)), b[y:y+100,x:x+100],
                                       atol=4e-6)

    def setUp(self):
        bank = Bank.__new__(Bank)
        bank.boxes = [(10,10,4,4)]
        bank.tiles = {'tileA':1.}
        bank.seconds = {'a':1.,'b':2.}
        bank.sources = {}
        frames = {}
        for name, level in [('a',80),('b',320)]:
            data = np.full((4,4),level,'uint16')
            bank.sources[name] = data,np.zeros((4,4),'uint8')
            frames[name] = np.eye(3), data, np.ones((4,4),bool), np.ones((4,4),'f')
        bank.data = [{'tileA':(np.eye(2,3),np.ones((4,4),'f'),(10,10,4,4),frames)}]
        self.bank = bank

    def test_distinct_coverage(self):
        a,n = self.bank.render(0,{'a':2,'b':1})
        np.testing.assert_allclose(a,15)
        np.testing.assert_equal(n,2)
        a,n = self.bank.render(0,{'b':3})
        np.testing.assert_allclose(a,20)
        np.testing.assert_equal(n,1)
        a,n = self.bank.render(0,{})
        np.testing.assert_equal(a,0)
        np.testing.assert_equal(n,0)

    def test_projective_shift_and_repeat(self):
        for shift in ((1,0),np.array([[1,0,1],[0,1,0],[0,0,1]])):
            a,n = self.bank.render(0,{'a':1},{'a':shift})
            np.testing.assert_equal(a[:,:3],10)
            np.testing.assert_equal(n[:,3],0)
        a,n = self.bank.render(0,{'a':1})
        np.testing.assert_equal(n,1)
