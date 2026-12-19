import unittest

import numpy as np

from probe import attenuation, signals
from recovery import match
from faint import search


class ProbeTests(unittest.TestCase):
    def test_attenuation(self):
        truth=dict(x=90,y=90,width=4,pct=2,angle=0)
        a=attenuation((180,180),[truth])
        self.assertAlmostEqual(a[90,90],.02)
        self.assertAlmostEqual(a[92,90],.01)
        self.assertEqual(a[90,150],0)

    def test_matching(self):
        t=dict(x=0,y=0,angle=0)
        a=dict(x1=-30,y1=0,x2=30,y2=0,id='a',flags='light')
        b=dict(a,x1=0,y1=-30,x2=0,y2=30,flags='')
        self.assertEqual(next(match([t],[a,b])),(1,0,'a'))
        self.assertEqual(next(match([t],[dict(a,y1=6,y2=6)])),(0,0,''))

    def test_design(self):
        rows=list(signals((4658,5929)))
        self.assertEqual(len(rows),770)
        self.assertEqual(sum(r['width']==2 and r['pct']==3 for r in rows),22)

    def test_blind(self):
        from contextlib import redirect_stdout
        import io
        t=dict(x=170,y=206,width=4,pct=4,angle=.51)
        a=attenuation((380,380),[t])
        with redirect_stdout(io.StringIO()):
            rows=search((1-a)*100,np.ones_like(a,'uint8'))
        candidates=[dict(zip(('x1','y1','x2','y2'),r['line']),id=str(i),flags='') for i,r in enumerate(rows)]
        self.assertTrue(next(match([t],candidates))[0])
