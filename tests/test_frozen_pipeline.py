import unittest

import numpy as np
import torch
from torch.nn import functional as F

from synapse_jepa.latent import DepthPredictor, reverse_context
from synapse_jepa.probes import AttentionProbe, recover_linear
from synapse_jepa.vjepa_smoke import video_input


class FrozenPipelineTest(unittest.TestCase):
    def test_pixel_interpolation_and_blanking_ignore_hidden_raw_voxels(self):
        rng = np.random.default_rng(17)
        cube = rng.integers(0, 256, (28, 28, 28), dtype=np.uint8)
        indices = np.arange(0, 24, 3)
        missing = np.array([False, True, False, False])
        changed = cube.copy()
        changed[indices[np.repeat(missing, 2)]] ^= 255
        settings = {"image_size": 32, "normalization": {
            "mean": [.485, .456, .406], "std": [.229, .224, .225],
        }}
        for interpolation in (False, True):
            left = video_input(cube, indices, missing, 2, 0, settings, interpolate=interpolation)
            right = video_input(changed, indices, missing, 2, 0, settings, interpolate=interpolation)
            torch.testing.assert_close(left, right, rtol=0, atol=0)
        self.assertGreater(left[:, :, 2:4].abs().max(), 0)

    def test_latent_interpolation_preserves_observations_and_handles_edges(self):
        features = F.normalize(torch.tensor([[[0., 0.], [1., 0.], [0., 0.], [0., 1.], [0., 0.]]]), dim=-1)
        missing = torch.tensor([[True, False, True, False, True]])
        output = recover_linear(features, missing)
        torch.testing.assert_close(output[~missing], features[~missing])
        torch.testing.assert_close(output[0, 0], features[0, 1])
        torch.testing.assert_close(output[0, -1], features[0, -2])
        torch.testing.assert_close(output[0, 2], F.normalize(torch.ones(2), dim=0))

    def test_predictor_ignores_hidden_inputs_and_preserves_visible_groups(self):
        torch.manual_seed(17)
        x = F.normalize(torch.randn(2, 4, 8), dim=-1)
        missing = torch.tensor([[False, False, False, False], [True, False, True, False]])
        model = DepthPredictor(8, 4, 16, 1, 4, 32, 0.).eval()
        original = model(x, missing)
        changed = x.clone()
        changed[missing] = 99
        torch.testing.assert_close(original, model(changed, missing))
        torch.testing.assert_close(original[~missing], x[~missing])
        original[missing].square().sum().backward()
        self.assertTrue(all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_attention_without_recovery_ignores_missing_features(self):
        torch.manual_seed(17)
        x = torch.randn(2, 4, 8)
        missing = torch.tensor([[False, False, False, False], [True, False, True, False]])
        reversed_x = reverse_context(x, missing)
        torch.testing.assert_close(reversed_x[1, ~missing[1]], x[1, ~missing[1]].flip(0))
        torch.testing.assert_close(reversed_x[missing], x[missing])
        head = AttentionProbe(8, 4, 16).eval()
        original = head(x, missing, ~missing)
        x[missing] = 99
        torch.testing.assert_close(original, head(x, missing, ~missing))