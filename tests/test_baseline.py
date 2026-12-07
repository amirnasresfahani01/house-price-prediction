import unittest

import pandas as pd

from src.train_model import DEFAULT_DATA, evaluate


class BaselineTests(unittest.TestCase):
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
