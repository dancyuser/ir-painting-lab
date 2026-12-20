import csv
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

import register
from compare import save
from calibration import identity
from geometry_stress import raw_trials, summarize


class HybridTests(unittest.TestCase):
    def test_series_and_ecc(self):
        with TemporaryDirectory(dir='.') as folder:
            root = Path(folder)
            out = root/'geo'
            a = np.full((32,42,3),90,'uint8')
            record = dict(status='full',sha256=identity(a),pixel_to_mm=np.eye(3).tolist(),
                          matches=24,coverage=1)
            names = ['ref.png','second.png','phone.png']
            for name in names:
                save(root/name,a)
            series = root/'series.json'
            series.write_text(json.dumps(dict(base=names[0],size_mm=[41,31],
                                               frames=dict.fromkeys(names,record))))
            (root/'frames.csv').write_text('id,mm,status\nref,50,ok\nsecond,85,ok\nb,50,dark\n')
            delta = np.eye(3)
            delta[0,2] = 1
            with patch.object(register,'SIZE',(42,32)), patch.object(register,'refine',return_value=delta) as ecc:
                register.hybrid(root,out,series,root/names[2])
                ecc.assert_called_once()
            np.testing.assert_allclose(np.load(out/'ref.npy'),np.eye(3))
            np.testing.assert_allclose(np.load(out/'second.npy'),delta)
            self.assertTrue((out/'visible.png').exists())
            with (out/'geometry.csv').open() as f:
                self.assertEqual(list(csv.DictReader(f))[-1]['status'],'dark')
            save(root/names[0],a+1)
            with self.assertRaisesRegex(ValueError,'mismatch'):
                register.hybrid(root,root/'other',series)

    def test_trials(self):
        items = [dict(id='a',line=[180,230,240,230],r=11)]
        def inspect(root,geo,out,batch,perturb):
            coords = np.full((3*len(batch),17,3,3,2),150.,'f')
            def sample():
                return perturb(coords,dict(group='g'),False).reshape(3,len(batch),-1,2)
            a,b = sample(),sample()
            np.testing.assert_allclose(a[:,0],150)
            self.assertFalse(np.allclose(a[:,1],b[:,1]))
            np.testing.assert_allclose(a[:,5:9],b[:,5:9])
            self.assertFalse(np.allclose(a[:,9:],b[:,9:]))
            for t in batch:
                t['frames'] = []
        with patch('geometry_stress.profiles.inspect',inspect):
            raw = list(raw_trials(Path('.'),items,2,5,[(1,1),(2,2)]))
        self.assertEqual(len(raw),13)
        rgb = [dict(id='a',level=i,group='ir') for i in range(3)]
        summary = next(summarize(items,raw,rgb))
        self.assertEqual(summary['rgb1'],1)
        self.assertEqual(summary['projective2'],0)
