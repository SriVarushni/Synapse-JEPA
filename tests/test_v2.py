import ast
from pathlib import Path
import unittest

import numpy as np

from synapse_jepa.v2.cache import grid_equivalence, grid_pool
from synapse_jepa.v2.folds import assign, inner_split, partition
from synapse_jepa.v2.guard import require_partition
from synapse_jepa.v2.latent_metrics import distance, retrieval, skill


class V2Test(unittest.TestCase):
    def test_quarantine_precedes_data_access(self):
        with self.assertRaises(PermissionError):
            partition({}, "test")
        with self.assertRaises(PermissionError):
            require_partition("test", final=True, lock=Path("missing-v2-lock.json"))

    def test_folds_are_deterministic_and_duplicates_coassigned(self):
        labels = np.repeat([0, 1], [75, 125])
        pairs = [(0, 1), (35, 136)]
        first = assign(labels, pairs, 2027, 5)
        np.testing.assert_array_equal(first, assign(labels, pairs, 2027, 5))
        self.assertEqual(len(set(first)), 5)
        self.assertTrue(all(first[a] == first[b] for a, b in pairs))
        for fold in range(5):
            self.assertLessEqual(abs(labels[first == fold].mean() - labels.mean()), .02)
        tr, va = inner_split(labels, .15, 2027)
        self.assertEqual(len(np.union1d(tr, va)), len(labels))
        self.assertEqual(len(np.intersect1d(tr, va)), 0)

    def test_latent_diagnostics(self):
        vectors = np.eye(6, dtype=np.float32)
        cosine, mse = distance(vectors, vectors)
        np.testing.assert_array_equal(cosine, 0)
        np.testing.assert_array_equal(mse, 0)
        self.assertEqual(skill(0., 1.), 1.)
        self.assertEqual(skill(1., 1.), 0.)
        self.assertEqual(retrieval(vectors, vectors, np.arange(6))["top1"], 1.0)

    def test_grid_pooling_reproduces_the_v1_spatial_mean(self):
        import torch

        rng = np.random.default_rng(0)
        tokens = torch.from_numpy((rng.standard_normal((2, 8 * 24**2, 768)) * 28).astype(np.float32))
        flat = tokens.reshape(2, 8, 24**2, 768).mean(axis=2)
        for grid in (1, 2, 4):
            cells = grid_pool(tokens, 8, 24, grid)
            self.assertEqual(cells.shape, (2, 8, grid**2, 768))
            torch.testing.assert_close(cells.mean(axis=2), flat, atol=1e-3, rtol=0)
        with self.assertRaises(ValueError):
            grid_pool(tokens, 8, 24, 5)

    def test_equivalence_bound_rejects_a_real_pooling_error(self):
        rng = np.random.default_rng(1)
        stored = (rng.standard_normal((3, 8, 4, 768)) * 28).astype(np.float16)
        observed = np.ones((3, 8), dtype=bool)
        observed[:, 5:] = False
        # Withheld slots are zero in both caches; comparing them is meaningless.
        same = grid_equivalence(stored, stored.mean(axis=2), observed=observed)
        self.assertLess(same["max_ulps"], 3.0)
        self.assertGreater(same["min_cosine"], 0.999999)
        self.assertEqual(same["observed_slots"], 3 * 5)
        self.assertGreater(grid_equivalence(stored, stored.mean(axis=2),
                                            observed=observed)["max_ulps"], 0.0)
        # A group shift is a genuine ordering error, not storage noise.
        reordered = grid_equivalence(np.roll(stored, 1, axis=1), stored.mean(axis=2),
                                     observed=observed)
        self.assertGreater(reordered["max_ulps"], 3.0)
        self.assertLess(reordered["min_cosine"], 0.99)

    def test_oracle_isolation(self):
        package = Path("synapse_jepa/v2")
        for path in package.glob("*.py"):
            if path.stem == "oracle":
                continue
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.ImportFrom):
                    self.assertNotEqual((node.module or "").split(".")[-1], "oracle", str(path))
                    self.assertNotIn("oracle", [name.name for name in node.names], str(path))
                if isinstance(node, ast.Import):
                    self.assertTrue(all(name.name.split(".")[-1] != "oracle" for name in node.names),
                                    str(path))
