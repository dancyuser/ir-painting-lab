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
