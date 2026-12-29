import unittest
from unittest.mock import patch

import numpy as np

from segmentation import prepare_dams_fold_scores, select_dast_M_via_dams


class DAMSFoldTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.x = rng.normal(size=(120, 2))
        self.d = np.arange(120) % 2
        self.y = rng.integers(0, 2, size=120).astype(float)

    def test_validation_outcomes_do_not_enter_dams_training_scores(self):
        for inner_folds in (None, 3):
            with self.subTest(inner_folds=inner_folds):
                def prepare(y):
                    return prepare_dams_fold_scores(
                        self.x, self.d, y, "linear", None, n_folds=3,
                        inner_crossfit_folds=inner_folds,
                    )

                train, val, gamma_train, gamma_val = prepare(self.y)[0]
                changed_y = self.y.copy()
                changed_y[val] += 1
                _, _, new_train, new_val = prepare(changed_y)[0]
                np.testing.assert_array_equal(new_train, gamma_train)
                propensity = np.bincount(self.d[train]) / len(train)
                expected_delta = (self.d[val, None] == np.arange(2)) / propensity
                np.testing.assert_allclose(new_val - gamma_val, expected_delta)

        without_inner = prepare_dams_fold_scores(
            self.x, self.d, self.y, "linear", None, n_folds=3,
        )
        self.assertFalse(np.allclose(without_inner[0][2], gamma_train))
        np.testing.assert_array_equal(without_inner[0][3], gamma_val)

    def test_tree_thresholds_are_computed_on_training_rows(self):
        folds = prepare_dams_fold_scores(
            self.x, self.d, self.y, "linear", None, n_folds=3,
        )
        from segmentation import dast_candidate_thresholds

        with patch("segmentation.dast_candidate_thresholds", wraps=dast_candidate_thresholds) as grid:
            select_dast_M_via_dams(
                self.x, self.d, self.y, np.zeros((len(self.x), 2)),
                [1, 2], 2, "dr", "dr", "gamma", 3, dams_folds=folds,
            )
        self.assertEqual(len(grid.call_args_list), 4)
        np.testing.assert_array_equal(grid.call_args_list[0].args[0], self.x)
        for call, (train, _, _, _) in zip(grid.call_args_list[1:], folds):
            np.testing.assert_array_equal(call.args[0], self.x[train])

    def test_missing_fold_scores_are_rejected(self):
        gamma = np.zeros((len(self.x), 2))
        with self.assertRaisesRegex(ValueError, "requires DR scores"):
            select_dast_M_via_dams(
                self.x, self.d, self.y, gamma, [1, 2], 2, "dr", "dr", "gamma", 3,
                dams_folds=None,
            )
