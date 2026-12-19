import unittest
import numpy as np
import cv2 as cv
from calibration import detect, uncertainty_grid
from boundary import Frame, preview, single
from series_bounds import solve
from lens_calibration import fit, rectify


class Boundaries(unittest.TestCase):
    def test_proportions_and_edge(self):
        a = np.zeros((500,700),np.uint8)
        a[60:440,110:590] = 200
        self.assertIsNotNone(detect(a,[480,380]))
        self.assertIsNone(detect(a,[1300,380]))
        self.assertIsNone(single(a[:360],[480,380]))

    def test_grid(self):
        q=[[10,10],[610,10],[610,410],[10,410]]
        result=uncertainty_grid(q,[300,200],[0,0,0,1])
        np.testing.assert_allclose(result,np.sqrt(.5),atol=1e-6)
        self.assertEqual(result.shape,(9,9))

    def test_lens(self):
        board=(8,6)
        xy=np.zeros((48,3),np.float32)
        xy[:,:2]=np.mgrid[:8,:6].T.reshape(-1,2)
        K=np.array([[600.,0,320],[0,600.,240],[0,0,1]])
        poses=[cv.projectPoints(xy,np.array([.08*i,.23,-.04*i]),np.array([-3.,-2.,10.+i/5]),
                                K,np.array([-.12,.03,0,0,0]))[0] for i in range(10)]
        model=fit(poses,board,(480,640))
        self.assertLess(model['rms_px'],.001)
        self.assertAlmostEqual(model['distortion'][0],-.12,places=3)
        with self.assertRaises(ValueError):
            rectify(np.ones((80,60),'uint8'),model)

    def test_consensus_and_crop(self):
        a=np.zeros((600,800),np.uint8)
        rng=np.random.default_rng(12)
        a[60:540,100:700]=cv.GaussianBlur(rng.integers(80,240,(480,600),dtype=np.uint8),(5,5),1)
        def frame(i,im):
            return Frame.build(str(i),im.shape,preview(im),[300,240])
        series=[frame(i,np.roll(a,i*2,axis=1)) for i in range(4)]
        series.extend([frame(4,a[130:470,180:620]),frame(5,a*0)])
        result=solve(series,[300,240])['frames']
        self.assertEqual(result['4']['status'],'fragment')
        self.assertEqual(result['5']['status'],'reject')
        for i in range(4):
            self.assertEqual(result[str(i)]['status'],'full')
            np.testing.assert_allclose(result[str(i)]['corners'][0],[100+2*i,60],atol=2)
