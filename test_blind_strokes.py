import unittest
from unittest.mock import patch

import numpy as np

from blind_strokes import detect, matching, detect_full


class BlindTests(unittest.TestCase):
    def test_locate_unseeded(self):
        y, x = np.mgrid[:160, :180]
        a = 8000 - 1400*np.exp(-((y-71)/4)**2 - ((x-106)/32)**4)
        mask = np.ones(a.shape, bool)
        proposals = detect(a, mask)
        line = [80, 71, 128, 71]
        hits = matching(proposals, line)
        self.assertGreater(len(hits), 0)
        self.assertTrue(np.all(np.diff(hits[:,5]) <= 0))
        self.assertEqual(len(detect(a, ~mask)), 0)
        self.assertEqual(detect(np.full_like(a, 1000), mask).shape, (0,6))

    def test_match_limits(self):
        rows = [[0,0,48,0,11,.04],[48,7,0,7,3,.07],[0,8,48,8,6,.12],
                [25,0,73,0,3,.5],[24,-24,24,24,11,.7]]
        hits = matching(rows, [0,0,48,0])
        np.testing.assert_allclose(hits[:,5], [.07,.04])

    def test_tile_ownership(self):
        image = np.ones((120, 350))
        first = np.array([[296.,120,344,120,11,.2]])
        second = np.array([[40.,120,88,120,11,.2]])
        with patch('blind_strokes.detect',side_effect=[first, second]):
            hits = detect_full(image, image)
        np.testing.assert_allclose(hits, [[232,56,280,56,11,.2]])

    def test_bad_mask(self):
        with self.assertRaises(ValueError):
            detect(np.ones((110,120)), np.ones((111,120)))
