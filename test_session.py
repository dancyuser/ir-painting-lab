import unittest
from session_qc import numbers, audit


class SessionTests(unittest.TestCase):
    def test_range(self):
        self.assertEqual(list(numbers('0071 – 0073, DSC_0076')), [71,72,73,76])
        with self.assertRaises(ValueError):
            list(numbers('9-1'))

    def test_missing_and_duplicate(self):
        step=dict(files='1-2,1',shots=3,light='both',f=50,seconds=.5)
        plan=dict(steps=[step],geometry=dict(a=5.6))
        row=dict(mm=50,iso=100,aperture=5.6,status='ok',seconds=.5)
        self.assertEqual([r[-1] for r in audit(plan,{'DSC_0001':row})],
                         ['ok','missing','duplicate'])

    def test_planned_shutter(self):
        step=dict(files='1-2',shots=2,light='L',f=50,seconds=.5,
                  frames=[dict(seconds=.5),dict(seconds=.25)])
        plan=dict(steps=[step],geometry=dict(a=5.6))
        row=dict(mm=50,iso=100,aperture=5.6,status='ok',seconds=.5)
        data={'DSC_0001':row,'DSC_0002':dict(row,seconds=.25)}
        self.assertEqual([r[-1] for r in audit(plan,data)],['ok','ok'])
        step['files']='1'
        self.assertIn('expected_2_got_1',next(audit(plan,data)))

    def test_capture_flags(self):
        from capture_qc import screen
        row=dict(id='x',group='a',seconds=1,blocks=10,softer_blocks=1)
        plane=dict(id='x',p99=260,black=10,white=1010,count=1000,at_white=0,at_limit=0)
        result=next(screen([plane]*3+[dict(plane,at_white=1)],[row]))
        self.assertEqual(result['review'],'inspect_highlights|compare_focus')
        self.assertEqual(result['p99_headroom_ev'],2)
