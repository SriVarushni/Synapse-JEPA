import unittest

import numpy as np

from synapse_jepa.baseline import features, metrics
from synapse_jepa.masks import depth_mask, frame_indices, interpolate_frames, masked_frames


class MasksTest(unittest.TestCase):
    def test_frame_sampling_and_center(self):
        indices = frame_indices(28, 16)
        self.assertEqual(len(set(indices)), 16)
        self.assertEqual((indices[0], indices[-1]), (0, 27))
        self.assertEqual(np.flatnonzero(depth_mask(8, 2)).tolist(), [3, 4])
        self.assertEqual(np.flatnonzero(depth_mask(8, 4)).tolist(), [2, 3, 4, 5])
        self.assertFalse(depth_mask(8, 0).any())
        self.assertEqual(np.flatnonzero(depth_mask(8, 2, "offcenter")).tolist(), [1, 2])
        self.assertEqual(np.flatnonzero(depth_mask(8, 4, "offcenter")).tolist(), [1, 2, 3, 4])

    def test_edge_masks_are_contiguous_and_label_free(self):
        for count in (1, 2, 4, 6):
            lead, trail = depth_mask(8, count, "edge_lead"), depth_mask(8, count, "edge_trail")
            self.assertEqual(int(lead.sum()), count)
            self.assertEqual(int(trail.sum()), count)
            self.assertEqual(np.flatnonzero(lead).tolist(), list(range(count)))
            self.assertEqual(np.flatnonzero(trail).tolist(), list(range(8 - count, 8)))
            self.assertFalse(lead.all())
            self.assertFalse(trail.all())
            # The two edges are disjoint only while at least half the groups stay observed.
            if 2 * count <= 8:
                self.assertFalse((lead & trail).any())
            # Deterministic and independent of the sample identity.
            self.assertTrue(np.array_equal(lead, depth_mask(8, count, "edge_lead", sample_id="x")))
            self.assertTrue(np.array_equal(trail, depth_mask(8, count, "edge_trail", seed=99)))
        self.assertFalse(depth_mask(8, 0, "edge_lead").any())
        self.assertFalse(depth_mask(8, 0, "edge_trail").any())
        with self.assertRaises(ValueError):
            depth_mask(8, 8, "edge_lead")

    def test_random_modes_are_reproducible_and_aligned(self):
        for mode in ("interior", "scattered"):
            first = depth_mask(8, 4, mode, sample_id="syn28/train/000005")
            second = depth_mask(8, 4, mode, sample_id="syn28/train/000005")
            np.testing.assert_array_equal(first, second)
            self.assertEqual(int(first.sum()), 4)
            if mode == "interior":
                self.assertFalse(first[[0, -1]].any())
                np.testing.assert_array_equal(np.diff(np.flatnonzero(first)), 1)

    def test_hidden_pixels_never_enter_features_or_interpolation(self):
        rng = np.random.default_rng(42)
        cube = rng.integers(0, 256, size=(28, 28, 28), dtype=np.uint8)
        indices = frame_indices(28, 16)
        for count in (2, 4):
            missing = depth_mask(8, count)
            altered = cube.copy()
            altered[indices[np.repeat(missing, 2)]] ^= 255
            clean, flags = masked_frames(cube, indices, missing, 2, 0)
            changed, _ = masked_frames(altered, indices, missing, 2, 0)
            np.testing.assert_array_equal(clean, changed)
            np.testing.assert_array_equal(features(cube, indices, missing, 2, 0),
                                          features(altered, indices, missing, 2, 0))
            np.testing.assert_array_equal(interpolate_frames(clean, flags, indices),
                                          interpolate_frames(changed, flags, indices))

    def test_interpolate_nonuniform_depth_and_edge(self):
        indices = np.array([0, 1, 2, 4, 5, 8])
        missing = np.array([True, False, True, True, False, True])
        frames = np.array([-10., 1., -10., -10., 5., -10.])
        expected = [1, 1, 2, 4, 5, 5]
        np.testing.assert_allclose(interpolate_frames(frames, missing, indices), expected)

    def test_metrics_label_order_and_undefined_auroc(self):
        self.assertEqual(metrics(np.array([0, 0, 1, 1]), np.array([.1, .2, .6, .8]), .5)
                         ["confusion_0_1"], [[2, 0], [0, 2]])
        self.assertIsNone(metrics(np.array([0, 0]), np.array([.1, .2]), .5)["auroc"])
