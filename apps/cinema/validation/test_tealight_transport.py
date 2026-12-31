"""Analytic fixtures for the end-of-step gas and aerosol probes."""
import unittest

import numpy as np

from tealight_transport_compare import compare, overlap

from tealight_transport import circulation, face_velocity, integrate, signed_swirl, track, width


class TransportTest(unittest.TestCase):
    def test_circulation_and_swirl_of_a_rotating_disk(self):
        z, x = np.mgrid[-2:3, -2:3]
        np.testing.assert_allclose(signed_swirl(-3 * z, 3 * x, 1, 1), 3)
        angle = np.arange(256) * (2 * np.pi / 256)
        points = np.stack((np.cos(angle), angle * 0, np.sin(angle)), axis=1)
        velocity = 3 * np.stack((-np.sin(angle), angle * 0, np.cos(angle)), axis=1)
        self.assertAlmostEqual(circulation(points, velocity), 6 * np.pi, places=2)

    def test_shear_has_curl_but_no_swirl(self):
        z, x = np.mgrid[-2:3, -2:3]
        np.testing.assert_array_equal(signed_swirl(3 * z, x * 0, 1, 1), 0)

    def test_staggered_linear_field_is_exact(self):
        z, y, x = np.indices((6, 6, 6))
        field = np.stack((x + 1, 2 * (y + 1), -(z + 1)), axis=-1)
        pts = np.array([[1.5, 3., 2.1], [2., 2.5, 3.25]])
        result = face_velocity(field, pts, np.zeros(3), np.ones(3))
        np.testing.assert_allclose(result, pts * [1, 2, -1])

    def test_uniform_optical_slab_obeys_path_length_and_units(self):
        meta = dict(shape=[2, 2, 2], eye=[1, -2, 1], scale=0.5, extent=[2, 2, 2],
                    forward=[0, 1, 0], right=[1, 0, 0], up=[0, 0, 1], focal=2000)
        voxels = np.array([[i, 1., 0.25] for i in range(8)])
        signal, tau = integrate(meta, voxels)
        length = 2 * np.sqrt(1 + ((100.5 - 384)**2 + (216 - 110.5)**2) / 2000**2)
        self.assertAlmostEqual(signal[0, 0], length)
        self.assertAlmostEqual(tau[0, 0], 0.125 * length)
        self.assertEqual(width(np.zeros_like(tau)), 0.)

    def test_track_matches_once_and_preserves_sign(self):
        source = dict(x=0., z=0., u=2.4, w=0., swirl=6., track=5)
        current = [dict(x=x, z=0., u=0., w=0., swirl=s) for x, s in
                   [(0.09, -7), (0.12, 7), (0.10, 5), (0.8, 7)]]
        self.assertEqual(track(current, [source], 6), 9)
        self.assertEqual([p["track"] for p in current], [6, 7, 5, 8])
        self.assertAlmostEqual(current[2]["opposite_distance"], 0.01)

    def test_missing_coverage_is_partitioned_by_optical_depth(self):
        camera = np.array([[17, 17, 17, 0]])
        rendered = np.array([[17, 0, 0, 17]])
        weights = np.array([[1., 0., 1., 0.]])
        fields = dict(raw=weights, condensed=weights * 0.8, signal=weights, tau=weights)
        row = compare(95, fields, rendered, camera)[0]
        self.assertEqual(row["missed"], 2)
        self.assertEqual(row["extra"], 1)
        self.assertEqual(row["missed_clear"], 1)
        self.assertEqual(row["liquid_overlap"], 1)
        self.assertIsNone(overlap(weights, weights * 0))
