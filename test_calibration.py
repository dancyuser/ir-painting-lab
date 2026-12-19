import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2 as cv
import numpy as np
from calibration import detect, identity, load_profile, measurement, project, transform
from compare import calibrated_inputs, main


class Calibration(unittest.TestCase):
    def setUp(self):
        self.p = np.array([[62,42],[551,56],[568,415],[35,430]],float)
        self.image = np.zeros((480,640,3),np.uint8)
        cv.fillConvexPoly(self.image, self.p.astype('i'), (180,180,180))

    def test_automatic_and_blank(self):
        np.testing.assert_allclose(detect(self.image), self.p, atol=4)
        self.assertIsNone(detect(self.image*0))

    def test_perspective(self):
        matrix = transform(self.p, [500,300])
        np.testing.assert_allclose(project(matrix,self.p),
                                   [[0,0],[500,0],[500,300],[0,300]], atol=1e-7)
        # Intersection of diagonals maps to physical center.
        p = np.column_stack([self.p,np.ones(4)])
        center = np.cross(np.cross(p[0],p[2]),np.cross(p[1],p[3]))
        np.testing.assert_allclose(project(matrix,center[:2]/center[2]),[[250,150]])
        self.assertAlmostEqual(measurement(self.p,[500,300],self.p[:2],[.4,.6,0,0])[1],.4)

    def test_propagation(self):
        quad = [[0,0],[500,0],[500,300],[0,300]]
        segment = [[50,50],[150,50]]
        d,u = measurement(quad,[250,150],segment,[1,1,0,1])
        self.assertAlmostEqual(d,50)
        self.assertAlmostEqual(u,np.sqrt(.2**2+2*.5**2))
        self.assertGreater(measurement(quad,[250,150],segment,[1,1,2,1])[1],u)
        with self.assertRaises(ValueError):
            measurement(quad,[250,150],segment,[-1,1,2,1])

    def test_invalid(self):
        for p,size in [(self.p,[0,3]),(self.p,[1,np.nan]),(self.p[[1,0,2,3]],[2,2]),
                       (self.p[[0,1,1,2]],[2,2])]:
            with self.assertRaises(ValueError):
                transform(p,size)

    def test_profile_and_compare(self):
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            folder = Path(tmp)
            profile = folder/'ir.calibration.json'
            data = dict(version=1,shape=list(self.image.shape),corners=self.p.tolist(),
                        size_mm=[500,300],sha256=identity(self.image))
            profile.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_profile(profile,self.image+1)
            for name in ['ir','one','two']:
                (folder/(name+'.png')).write_bytes(cv.imencode('.png',self.image)[1].tobytes())
            args = argparse.Namespace(folder=folder,ref='ir',visible=folder/'ir.png',
                                      ir_calibration=profile,rgb_calibration=profile,
                                      size=None,frames=['one','two'])
            calibrated_inputs(args,self.image)
            self.assertEqual(args.size,[2156,1294])
            args.size = [501,301]
            with patch('compare.align',return_value=(np.eye(3),30)), \
                 patch('compare.detect',return_value=[(12,10,20,60,30)]):
                main(args)
            self.assertIn('10.0,20.0,60.0,30.0',(folder/'candidates.csv').read_text())
            other = folder/'other.json'
            data['size_mm'] = [300,500]
            other.write_text(json.dumps(data))
            args.rgb_calibration = other
            with self.assertRaises(ValueError):
                calibrated_inputs(args,self.image)

    def test_editor(self):
        import tkinter as tk
        from calibrate import Editor
        try:
            window = tk.Tk()
        except tk.TclError:
            self.skipTest('No display')
        window.withdraw()
        self.addCleanup(window.destroy)
        with tempfile.TemporaryDirectory(dir='.') as tmp:
            path = Path(tmp)/'test.json'
            editor = Editor(window,self.image,path,[500,300])
            event = argparse.Namespace(width=640,height=480)
            editor.resize(event)
            old = editor.points.copy()
            editor.nudge([1,0])
            self.assertEqual(editor.points[0,0], old[0,0]+1)
            editor.measure.set(True)
            editor.mode()
            for x in [120,240]:
                editor.press(argparse.Namespace(x=x,y=140))
            with patch('tkinter.messagebox.showerror',side_effect=AssertionError), patch('tkinter.messagebox.showinfo'):
                editor.save()
            saved = load_profile(path,self.image)
            self.assertGreater(saved['sigma_mm'],0)
            self.assertEqual(saved['corners'],editor.points.tolist())
            again = Editor(window,self.image,path)
            self.assertEqual(again.profile()['length_mm'],saved['length_mm'])
            again.clear()
            self.assertNotIn('length_mm',again.profile())
