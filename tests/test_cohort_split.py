"""Regression checks for the fixed tuning and experiment partitions."""
import unittest

import numpy as np
from mu_hparams import default_mu_hparams_path

from cohort_split import (
    PARTITIONS, cohort_indices, cohort_size, split_metadata, validate_tuning_partition,
)


class FixedSplitTests(unittest.TestCase):
    def test_partitions_are_disjoint_exhaustive_and_seed_independent(self):
        for dataset, (total, held_out) in PARTITIONS.items():
            with self.subTest(dataset=dataset):
                tune = cohort_indices(dataset, total, 1, 42, tuning=True)
                experiment = cohort_indices(dataset, total, 1, 1088)
                self.assertEqual(len(tune), held_out)
                self.assertEqual(len(experiment), total - held_out)
                counts = np.bincount(np.concatenate([tune, experiment]), minlength=total)
                self.assertTrue(np.all(counts == 1))
                is_tuning = np.zeros(total, dtype=bool)
                is_tuning[tune] = True
                for seed, fraction in [(0, 0.025), (42, 0.05), (7, 0.15), (99, 1)]:
                    for tuning in (False, True):
                        rows = cohort_indices(dataset, total, fraction, seed, tuning=tuning)
                        self.assertTrue(np.all(is_tuning[rows] == tuning))
                        np.testing.assert_array_equal(
                            rows, cohort_indices(dataset, total, fraction, seed, tuning=tuning)
                        )

    def test_sample_sizes(self):
        self.assertEqual(cohort_size("lazada", 1, tuning=True), 36333)
        self.assertEqual(cohort_size("lazada", 1), 145336)
        self.assertEqual(cohort_size("lazada", 0.25), 36334)
        self.assertEqual(cohort_size("hillstrom", 1), 51200)
        self.assertEqual(cohort_size("hillstrom", 1, tuning=True), 12800)
        self.assertEqual(cohort_size("hillstrom", 0.29), 14848)
        self.assertEqual(cohort_size("criteo", 1), 1328062)
        self.assertEqual(cohort_size("criteo", 1, tuning=True), 69898)
        self.assertEqual(cohort_size("criteo", 0.025), 33201)
        self.assertEqual(cohort_size("criteo", 0.05), 66403)
        self.assertEqual(cohort_size("criteo", 0.1), 132806)
        self.assertEqual(cohort_size("criteo", 0.15), 199209)

    def test_criteo_rejects_previous_tuning_partition(self):
        current = split_metadata("criteo")
        previous = dict(current, tuning_rows=139796, experiment_rows=1258164)
        validate_tuning_partition({"target": "conversion", "data_split": current}, "criteo", "conversion")
        with self.assertRaises(ValueError):
            validate_tuning_partition({"target": "conversion", "data_split": previous}, "criteo", "conversion")

    def test_lazada_shared_parameters(self):
        old = dict(split_metadata("lazada"), tuning_rows=72667, experiment_rows=109002)
        validate_tuning_partition({"target": "response", "data_split": old}, "lazada", "response")
        with self.assertRaises(ValueError):
            validate_tuning_partition({"target": "response", "data_split": dict(old, seed=7)},
                                      "lazada", "response")
        path = default_mu_hparams_path("lazada", "response")
        self.assertEqual(path.parts[-2:], ("lazada", "response.json"))

    def test_reject_incompatible_inputs(self):
        for fraction in (0, -0.5, 1.01, float("nan")):
            with self.assertRaises(ValueError):
                cohort_size("hillstrom", fraction)
        with self.assertRaises(ValueError):
            cohort_indices("criteo", 698980, 1, 0)
        valid = {"target": "conversion", "data_split": split_metadata("hillstrom")}
        validate_tuning_partition(valid, "hillstrom", "conversion")
        for payload in ({}, dict(valid, target="visit"), dict(valid, data_split=split_metadata("criteo"))):
            with self.assertRaises(ValueError):
                validate_tuning_partition(payload, "hillstrom", "conversion")
