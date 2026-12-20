import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np

from rediscover import geometry, apply_shifts
from geometry_stress import raw_trials
from resample_mosaic import plans


class ReplayTests(unittest.TestCase):
    def test_equal_coordinates(self):
        groups={'general':['a','b'],'tile':['c']}
        cfg=dict(seed=101,samples=2,general=[1.,2.],close=[1.5,3.])
        shifts=geometry(groups,{'tile'},cfg)
        names=['base']+[f'{k}_{i}_{j}' for k in ('frame','bracket','projective')
                        for i in (1,2) for j in (0,1)]
        def inspect(root,geo,out,batch,perturb):
            coords=np.zeros((3*len(batch),17,3,3,2),'f')
            for group,ids in groups.items():
                for name in ids:
                    trial=perturb(coords,dict(group=group,id=name),group=='tile')
                    replay=apply_shifts(coords,names,shifts,name)
                    np.testing.assert_allclose(trial,replay,atol=.001)
                    # At a corner each projective displacement has the specified
                    # magnitude in common pixels, converted to the 85mm mosaic.
                    idx=names.index('projective_2_0')
                    self.assertAlmostEqual(np.linalg.norm(trial[idx,0,0,0]),
                                           (3 if group=='tile' else 2)*2.75,places=4)
            for t in batch:
                t['frames']=[]
        with patch('profiles.inspect',inspect):
            list(raw_trials(Path('.'),[dict(id='axis',r=6,line=[100,100,148,100])],
                            2,101,[(1,1.5),(2,3)]))

    def test_membership(self):
        groups={'a':['a1','a2'],'b':['b1','b2']}
        draws=plans(groups,['a'],3)
        self.assertEqual(sum(draws['drop_b'].values()),2)
        self.assertEqual(sum(draws['omit_a1'].values()),3)
        self.assertNotIn('omit_b1',draws)
