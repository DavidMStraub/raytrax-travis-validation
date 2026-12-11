import unittest

import numpy as np

from profiles import deposition_centroid


class DepositionCentroidTest(unittest.TestCase):
    def test_subdividing_a_ray_preserves_its_centroid(self):
        # ρ goes from 0 to 1 and back. Each leg absorbs half the arriving power.
        # Integrating ρ against the exponential power loss gives 1 / (3 ln 2).
        depth = np.log(2.0)
        for points in ([0.0, 1.0, 2.0], [0.0, 0.1, 0.75, 1.0, 1.3, 2.0]):
            with self.subTest(points=points):
                rho = np.interp(points, [0.0, 1.0, 2.0], [0.0, 1.0, 0.0])
                tau = np.asarray(points) * depth
                self.assertAlmostEqual(
                    deposition_centroid(rho, tau), 1 / (3 * depth), places=14
                )

    def test_optically_thin_and_thick_segments(self):
        cases = [(1e-20, 0.5), (1e-8, 0.5 - 1e-8 / 12), (1000.0, 0.001)]
        for depth, expected in cases:
            with self.subTest(depth=depth):
                result = deposition_centroid([0.0, 1.0], [0.0, depth], min_absorbed=0.0)
                self.assertAlmostEqual(result, expected, places=14)

    def test_initial_loss_belongs_to_the_first_sample(self):
        result = deposition_centroid([0.3, 0.6, 0.9], [0.5, 0.5, 0.4])
        self.assertAlmostEqual(result, 0.3)

    def test_negligible_absorption_has_no_centroid(self):
        for tau in ([], [0.0], [0.0, 0.0], [0.0, 1e-12]):
            with self.subTest(tau=tau):
                self.assertTrue(np.isnan(deposition_centroid(np.zeros(len(tau)), tau)))
