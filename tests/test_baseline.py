import unittest

import pandas as pd
from sklearn.model_selection import train_test_split

from src.train_model import DEFAULT_DATA, evaluate


class BaselineTests(unittest.TestCase):
    def test_holdout_diagnostics(self):
        report = evaluate(pd.read_csv(DEFAULT_DATA))
        metrics = report["ridge"]
        self.assertGreater(metrics["p90_absolute_error"], metrics["median_absolute_error"])
        self.assertGreaterEqual(metrics["median_absolute_error"], 0)

    def test_infinite_prices_and_insufficient_training_rows(self):
        data = pd.read_csv(DEFAULT_DATA)
        with self.assertRaisesRegex(ValueError, "7 rows"):
            evaluate(data.head(6))
        for price in (float("inf"), float("-inf")):
            with self.assertRaisesRegex(ValueError, "finite"):
                evaluate(data.assign(SalePrice=price))

    def test_holdout_and_error_comparison(self):
        report = evaluate(pd.read_csv(DEFAULT_DATA))
        self.assertEqual((report["train_rows"], report["test_rows"]), (1168, 292))
        for metric in ("mae", "rmse"):
            self.assertGreater(report["ridge"][metric], 0)
            self.assertLess(report["ridge"][metric], report["median"][metric])

    def test_missing_target_column(self):
        data = pd.read_csv(DEFAULT_DATA)
        with self.assertRaisesRegex(ValueError, "Missing required columns"):
            evaluate(data.drop(columns=["SalePrice"]))

    def test_invalid_target(self):
        data = pd.read_csv(DEFAULT_DATA)
        data.loc[data.index[0], "SalePrice"] = float("nan")
        with self.assertRaisesRegex(ValueError, "SalePrice"):
            evaluate(data)

    def test_cross_validation_metrics(self):
        report = evaluate(pd.read_csv(DEFAULT_DATA))
        for name in ("median", "ridge"):
            for metric in ("cv_mae_mean", "cv_rmse_mean"):
                self.assertGreaterEqual(report[name][metric], 0)

    def test_missing_predictor_is_rejected(self):
        data = pd.read_csv(DEFAULT_DATA)
        with self.assertRaisesRegex(ValueError, "Missing required columns: GrLivArea"):
            evaluate(data.drop(columns=["GrLivArea"]))

    def test_nonnumeric_target_is_rejected(self):
        data = pd.read_csv(DEFAULT_DATA)
        data["SalePrice"] = data["SalePrice"].astype(str)
        with self.assertRaisesRegex(ValueError, "SalePrice"):
            evaluate(data)

    def test_missing_predictors_and_unseen_holdout_category(self):
        data = pd.read_csv(DEFAULT_DATA)
        train, holdout = train_test_split(
            data.index, test_size=0.2, random_state=42
        )
        data.loc[train[0], "GrLivArea"] = float("nan")
        data.loc[train[1], "Neighborhood"] = float("nan")
        data.loc[holdout[0], "Neighborhood"] = "synthetic-unseen-neighborhood"
        before = data.copy(deep=True)
        report = evaluate(data)
        self.assertEqual(report["test_rows"], 292)
        self.assertGreater(report["ridge"]["mae"], 0)
        self.assertGreaterEqual(report["ridge"]["rmse"], report["ridge"]["mae"])
        pd.testing.assert_frame_equal(data, before)

    def test_repeated_evaluation_is_deterministic(self):
        data = pd.read_csv(DEFAULT_DATA)
        self.assertEqual(evaluate(data), evaluate(data))
