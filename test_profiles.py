import unittest
import numpy as np
from dense_edges import blend
from profiles import samples, assess, contrast, extract
from rank_strokes import evaluate, visible_check


class StrokeTests(unittest.TestCase):
    def test_overlap(self):
        field=np.random.default_rng(1).uniform(0,1,(351,807)).astype('f')
        np.testing.assert_allclose(blend(field,lambda t:t,(96,128)),field,atol=1e-6)

    def setUp(self):
        self.lines=np.float32([[60,100,230,100]])
        self.pts=samples(self.lines,np.array([16]))
        self.img=np.full((210,300),200,'uint16')
        self.img[95:106]=140

    def test_two_flanks(self):
        depth,extent=contrast(extract(self.img,self.pts))
        self.assertAlmostEqual(depth[0],.3)
        self.assertEqual(extent[0],1)
        self.img[:95]=130
        self.assertLess(contrast(extract(self.img,self.pts))[0][0],0)

    def test_mask_and_boundary(self):
        mask=np.zeros_like(self.img,'uint8')
        mask[100,60:200]=255
        good,_,_,inside=assess(self.pts,self.img,np.eye(3),mask)
        self.assertFalse(good[0])
        self.assertTrue(inside[0])
        self.assertFalse(assess(self.pts+100,self.img,np.eye(3),mask)[3][0])

    def test_visible_offset(self):
        item={'line':self.lines[0]*2.75,'r':44}
        rgb=np.repeat(self.img[:,:,None],3,axis=2).astype('uint8')
        self.assertGreater(visible_check([item],np.roll(rgb,4,axis=0))[0],.2)

    def test_evidence(self):
        item=dict(visible=0,rgb=.01,score=1,frames=[])
        for k in ['85','F','L','R']:
            for i in range(4):
                item['frames'].append(['file',i,k,'valid',1,.12,True,[0,.02]])
        self.assertEqual(evaluate(item)['flags'],[])
        for row in item['frames']:
            if row[2]=='L':
                row[6]=False
        self.assertEqual(evaluate(item)['flags'],['light'])
