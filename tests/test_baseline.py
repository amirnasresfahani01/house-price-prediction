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
