import unittest
import numpy as np
from neural import tiled
from fusion import median, group


class Series(unittest.TestCase):
    def test_partial(self):
        a=np.array([[np.nan,10],[100,np.nan]])
        b=np.array([[2,30],[np.nan,np.nan]])
        np.testing.assert_array_equal(median([a,b]),[[2,20],[100,0]])

    def test_tiles(self):
        a=np.random.default_rng(11).integers(0,256,(707,1027,3),dtype='uint8')
        np.testing.assert_array_equal(tiled(a,lambda x:x[:,:,0]),a[:,:,0])

    def test_light(self):
        for mm,ratio,expected in [(85,-1,'close'),(50,-1,'right'),(50,1,'left'),(50,0,'front')]:
            self.assertEqual(group(dict(mm=mm,left_right=ratio)),expected)
