import unittest

import numpy as np

from estimation import _fit_logistic_or_fallback


class LogisticActionTest(unittest.TestCase):
    def fit(self, outcomes, arms):
        return _fit_logistic_or_fallback(
            np.zeros((len(outcomes), 1)), np.asarray(outcomes),
            np.asarray(arms), np.arange(2), 2,
        )

    def test_sparse_and_single_class_arms_can_fit(self):
        for outcomes in ([0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 1, 1]):
            with self.subTest(outcomes=outcomes):
                fit = self.fit(outcomes, [0, 0, 1, 1])
                self.assertIsNotNone(fit)
                self.assertGreater(fit[2][1], 0)

    def test_unsupported_segments_fall_back(self):
        for outcomes in ([0, 0], [1, 1], [0, 2]):
            self.assertIsNone(self.fit(outcomes, [0, 1]))
        self.assertIsNone(self.fit([0, 1], [0, 0]))
