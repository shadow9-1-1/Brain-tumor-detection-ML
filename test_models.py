import unittest

import numpy as np
from threadpoolctl import threadpool_limits

from dataset import LABELS
from models import MODELS, build_model
from train import evaluate, split_indices


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.y = np.repeat(LABELS, [30, 32, 34, 36])
        self.X = np.random.default_rng(42).normal(size=(len(self.y), 189))
        self.train, self.valid, self.test = split_indices(self.y)

    def test_disjoint_reproducible_partitions(self):
        splits = (self.train, self.valid, self.test)
        np.testing.assert_array_equal(np.sort(np.concatenate(splits)), np.arange(len(self.y)))
        for subset, rerun in zip(splits, split_indices(self.y)):
            np.testing.assert_array_equal(subset, rerun)
            self.assertEqual(set(self.y[subset]), set(LABELS))

    def test_training_only_and_probabilities(self):
        for name in MODELS:
            with self.subTest(name=name), threadpool_limits(limits=1):
                model = build_model(name).fit(self.X[self.train], self.y[self.train])
                steps = model.named_steps
                np.testing.assert_allclose(steps["scale"].mean_, self.X[self.train].mean(axis=0))
                self.assertEqual(steps["pca"].n_samples_, len(self.train))
                self.assertEqual(steps["pca"].n_components_, 35)
                counts = np.unique(self.y[self.train], return_counts=True)[1]
                generated = sum(steps["smote"].sampling_strategy_.values())
                self.assertEqual(len(self.train) + generated, max(counts) * len(LABELS))
                metrics, predictions, probabilities = evaluate(
                    model, self.X[self.test], self.y[self.test])
                self.assertEqual(len(predictions), len(self.test))
                self.assertEqual(probabilities.shape, (len(self.test), 4))
                np.testing.assert_allclose(probabilities.sum(axis=1), 1)
                self.assertTrue(all(0 <= value <= 1 for value in metrics.values()))
