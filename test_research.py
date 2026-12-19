import unittest
import numpy as np

from curves import despike, coverage, ridges
from consensus import score
from paired_light import compare
from edge_width import widths


class ResearchTests(unittest.TestCase):
    def test_known_edge(self):
        import math
        x=np.linspace(-18,18,145)
        y=np.array([100+40*(1+math.erf(i/(3*2**.5))) for i in x])
        self.assertAlmostEqual(widths(y[None])[0],2.563*3,delta=.3)
        self.assertAlmostEqual(widths(y[::-1][None])[0],2.563*3,delta=.3)
        self.assertTrue(np.isnan(widths(np.ones((1,145)))[0]))

    def test_light(self):
        both=np.array([[6,10,0]],'f')
        result=compare(both,both/3,2*both/3,10)
        self.assertAlmostEqual(result['direction'][0,0],-1/3)
        self.assertEqual(result['residual'][0,0],0)
        self.assertTrue(np.isnan(result['direction'][0,1:]).all())
        with self.assertRaises(ValueError):
            compare(both,both.T,both,10)

    def test_repeat_weight(self):
        def row(g,k,d):
            return ['id',g,k,'valid',1,d,False,[0.,0.]]
        it=dict(id=1,visible=0,rgb=0,flags=['light'],
                frames=[row('a','85',.02),row('b','85',.02),row('f','F',.02),
                        row('L','L',.02),row('r','R',.02)])
        self.assertEqual(score(it)['weak'],1)
        it['frames'].extend([row('r2','R',-.01)]*100)
        self.assertAlmostEqual(score(it)['R_score'],.005)
        self.assertEqual(score(it)['weak'],0)

    def test_periodic(self):
        img=np.tile(np.cos(2*np.pi*np.arange(512)/8),(512,1)).astype('f')
        cleaned,peaks=despike(img)
        self.assertTrue(peaks)
        self.assertLess(cleaned.std(),img.std()*.75)
        flat=np.ones_like(img)
        self.assertTrue(np.array_equal(despike(flat)[0],flat))

    def test_curve_proximity(self):
        thin=np.eye(160,dtype='uint8')
        path=np.array([np.arange(100),np.arange(100)])
        self.assertEqual(coverage(thin,[(None,0,path)])[0],1)
        path[1]+=20
        self.assertEqual(coverage(thin,[(None,0,path)])[0],0)

    def test_dark_valley_and_step(self):
        y,x=np.mgrid[:180,:180]
        dark=np.float32(1-.12*np.exp(-.5*((x-90)/2)**2))
        self.assertGreater(ridges(dark)[:,88:93].sum(),140)
        step=np.float32(.8+.2*(x>90))
        self.assertEqual(ridges(step).sum(),0)

    def test_curved_ridge(self):
        y,x=np.mgrid[:180,:180]
        center=90+22*((y-90)/90)**2
        dark=np.float32(1-.12*np.exp(-.5*((x-center)/3)**2))
        path=np.array([np.rint(center[:,0]).astype(int),y[:,0]])
        self.assertGreater(coverage(ridges(dark),[(None,0,path)])[0],.8)
