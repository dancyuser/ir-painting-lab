import unittest
import numpy as np
import cv2 as cv
from compare import detect, align, features


class Detection(unittest.TestCase):
    def test_line_and_controls(self):
        blank = np.full((240,320),150,'uint8')
        line = cv.line(blank.copy(),(80,100),(220,100),50,6)
        rgb = lambda a: cv.cvtColor(a,cv.COLOR_GRAY2BGR)
        self.assertTrue(detect([line]*3,rgb(blank)))
        self.assertFalse(detect([line]*3,rgb(line)))
        self.assertFalse(detect([line,blank,blank],rgb(blank)))

    def test_no_features(self):
        f = features(np.zeros((300,400),'uint8'))
        self.assertIsNone(align(f,f)[0])

    def test_translation(self):
        a = np.random.default_rng(7).integers(0,256,(800,900),dtype='uint8')
        H,_ = align(features(a),features(np.roll(a,12,axis=1)))
        self.assertAlmostEqual(H[0,2],12,delta=1)
