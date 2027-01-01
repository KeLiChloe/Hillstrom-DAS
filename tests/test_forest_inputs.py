import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from sklearn.preprocessing import StandardScaler

import run_sims as rs
from scripts.finetune import finetune_policytree as tuning


class ForestInputsTest(unittest.TestCase):
    def setUp(self):
        self.X = np.column_stack([np.arange(12.) * 150, np.arange(12.) % 3])
        self.D = np.arange(12) % 2
        self.y = self.D.astype(float)

    def test_new_and_resumed_inputs(self):
        X, D, y = self.X, self.D, self.y
        group = ['policytree', 'causal_forest_1000']

        def prepare(*args, timings, **kwargs):
            timings['common_time'] = 0.
            return X[:8], X[8:], D[:8], D[8:], y[:8], y[8:], None, np.ones((8, 2))

        for dataset, raw, training_only in [
            ('hillstrom', True, True), ('lazada', True, True), ('criteo', True, True),
            ('hillstrom', False, True), ('hillstrom', False, False),
        ]:
            with self.subTest(dataset=dataset, raw=raw, training_only=training_only), \
                 patch.object(rs, 'ALGO_LIST', group), \
                 patch.dict(rs.DATASET_LOADERS, {dataset: lambda **kw: (X, y, D)}), \
                 patch.object(rs, 'prepare_pilot_impl', prepare), \
                 patch.object(rs, 'fit_multiarm_causal_forest') as fit, \
                 patch.object(rs, 'predict_best_action_multiarm', return_value=(None, np.ones((4, 2)))) as predict, \
                 patch.object(rs, 'run_policytree_individual', return_value=D[8:]) as policy, \
                 patch.object(rs, '_record_ope_scores'):
                rs.run_single_experiment(
                    1., .5, .5, dataset, 'response' if dataset == 'lazada' else 'conversion',
                    'linear', 'dr', 'dr', 42, 'diff_in_means', save_offline_data=False,
                    min_leaf_size=None, policytree_config={}, raw_forest_inputs=raw,
                    training_only_scaling=training_only,
                )
                expected = X if raw else StandardScaler().fit(X[:8] if training_only else X).transform(X)
                np.testing.assert_array_equal(fit.call_args.args[0], expected[:8])
                np.testing.assert_array_equal(predict.call_args.args[1], expected[8:])
                np.testing.assert_array_equal(policy.call_args.args[0], expected[:8])
                np.testing.assert_array_equal(policy.call_args.args[3], expected[8:])

    def test_policytree_tuning_uses_raw_fold_rows(self):
        train, val = np.arange(8), np.arange(8, 12)
        args = SimpleNamespace(dataset='hillstrom', target='conversion', seed=42)
        with patch.object(tuning, 'prepare_policytree', return_value=(None, None)) as prepare:
            tuning._policytree_fold(1, (train, val), self.X, self.D, self.y, args, [], progress=None)
        np.testing.assert_array_equal(prepare.call_args.args[0], self.X[train])
        np.testing.assert_array_equal(prepare.call_args.args[3], self.X[val])
