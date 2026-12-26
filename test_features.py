import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from dataset import LABELS, unique_images
from features import extract, glcm_features, preprocess


class FeatureTests(unittest.TestCase):
    def test_deduplicate_before_split_and_detect_conflicts(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for split in ("Training", "Testing"):
                for i, label in enumerate(LABELS):
                    path = root / split / label / "slice.jpg"
                    path.parent.mkdir(parents=True)
                    cv2.imwrite(str(path), np.full((32, 32), 30 * i, np.uint8))
            self.assertEqual(len(unique_images(root)), 4)
            (root / "Testing/glioma/slice.jpg").write_bytes(
                (root / "Training/notumor/slice.jpg").read_bytes())
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                unique_images(root)

    def test_features_are_finite_and_repeatable(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "slice.png"
            image = np.zeros((90, 120), np.uint8)
            cv2.ellipse(image, (60, 45), (40, 30), 20, 0, 360, 140, -1)
            cv2.circle(image, (55, 62), 7, 235, -1)
            cv2.imwrite(str(path), image)
            row = extract(path)
            self.assertEqual(row.shape, (189,))
            self.assertTrue(np.isfinite(row).all())
            np.testing.assert_array_equal(row, extract(path))

    def test_constant_image_rejected(self):
        with self.assertRaisesRegex(ValueError, "constant"):
            preprocess(np.zeros((32, 32), np.uint8))

    def test_uniform_glcm(self):
        image = np.full((32, 32), 80, np.uint8)
        matrix = list(glcm_features(image, np.full_like(image, 255)))
        np.testing.assert_allclose(matrix, [0, 1, 1, 1] * 12)
