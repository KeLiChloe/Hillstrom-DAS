import unittest
from unittest.mock import patch

import numpy as np

from outcome_model import fit_mu_models, make_mu_model, predict_mu_values


class MuPreprocessingTests(unittest.TestCase):
    def test_mlp_tuning_preserves_training_rule_in_saved_params(self):
        import json
        from scripts.finetune.finetune_mu import _best_candidate, _param_grid
        from mu_hparams import _params_for_type

        for dataset, target in (("hillstrom", "conversion"), ("criteo", "conversion"), ("lazada", "response")):
            for kind in ("mlp_reg", "mlp_clf"):
                with self.subTest(dataset=dataset, kind=kind):
                    grid = _param_grid(kind, dataset=dataset, target=target)
                    self.assertTrue(all(p["early_stopping"] is False for p in grid))
                    self.assertEqual(len({(p["hidden_layer_sizes"], p["alpha"]) for p in grid}), 36)
                    best = _best_candidate(kind, grid, list(range(len(grid))))
                    payload = json.loads(json.dumps({"models": {kind: best}}))
                    params = _params_for_type(payload, kind)
                    model = make_mu_model(kind, params=params, y=[0, 1], target=target)
                    self.assertFalse(model[-1].early_stopping)
                    self.assertEqual(getattr(model, "clip_binary_mu", False), kind == "mlp_reg")
                    self.assertFalse(make_mu_model("mlp_reg", params=params)[-1].early_stopping)

        for dataset, target in (("criteo", "visit"), ("hillstrom", "spend")):
            for kind in ("mlp_reg", "mlp_clf"):
                self.assertEqual(_param_grid(kind, dataset=dataset, target=target), _param_grid(kind))

    def test_scaling_uses_only_training_rows_for_each_arm(self):
        X = np.array([[0.], [2.], [100.], [106.]])
        for kind in ("mlp_reg", "mlp_clf", "logistic"):
            with self.subTest(kind=kind):
                params = {} if kind == "logistic" else dict(
                    hidden_layer_sizes=(3,), solver="lbfgs", early_stopping=False
                )
                models = fit_mu_models(X, [0, 0, 1, 1], [0, 1, 0, 1], kind, mu_hparams=params)
                for arm, model in models.items():
                    pred = predict_mu_values(model, [[-1000.], [1000.]])
                    self.assertTrue(np.all((0 <= pred) & (pred <= 1)))
                    np.testing.assert_allclose(model[0].mean_, [1 if arm == 0 else 103])
                    np.testing.assert_allclose(model[0].scale_, [1 if arm == 0 else 3])

    def test_binary_regressions_clip_before_evaluation(self):
        for kind in ("linear", "mlp_reg", "lightgbm_reg", "xgboost_reg"):
            with self.subTest(kind=kind):
                model = make_mu_model(kind, y=[0, 1])
                with patch.object(model, "predict", return_value=np.array([-.3, .4, 1.2])):
                    np.testing.assert_allclose(predict_mu_values(model, [[1], [2], [3]]), [0, .4, 1])

    def test_continuous_outcome_and_effects_are_unbounded(self):
        for y in (None, [0., 2.]):
            model = make_mu_model("linear", y=y)
            model.fit([[0], [1]], [0., 2.])
            np.testing.assert_allclose(predict_mu_values(model, [[-1], [2]]), [-2, 4])

    def test_target_overrides_observed_values_in_tiny_folds(self):
        for target in ("conversion", "visit", "response", "spend"):
            model = fit_mu_models([[0], [1]], [0, 0], [0, 1], "linear", target=target)[0]
            expected = [-1, 2] if target == "spend" else [0, 1]
            np.testing.assert_allclose(predict_mu_values(model, [[-1], [2]]), expected)

    def test_segmentation_matches_original_hillstrom_scale(self):
        from data_utils import segmentation_scaler
        from sklearn.preprocessing import StandardScaler

        X = np.array([[10., 0.], [25., 0.], [1800., 1.]])
        old = StandardScaler().fit_transform(X)
        scaler = segmentation_scaler("hillstrom", X)
        np.testing.assert_array_equal(scaler.transform(X[:2]), old[:2])
        np.testing.assert_array_equal(scaler.transform(X[2:]), old[2:])
        self.assertIsNone(segmentation_scaler("criteo", X))
