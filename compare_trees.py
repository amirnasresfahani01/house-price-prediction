"""Compare boosted trees on the same six features and fixed split as Ridge."""

import json

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from src.train_model import CATEGORICAL, DEFAULT_DATA, NUMERIC
from xgboost import XGBRegressor


def compare():
    frame = pd.read_csv(DEFAULT_DATA)
    x, hold, y, target = train_test_split(
        frame[NUMERIC + CATEGORICAL], frame.SalePrice, test_size=0.2, random_state=42
    )
    a = pd.get_dummies(x, dtype=float)
    b = pd.get_dummies(hold, dtype=float).reindex(columns=a.columns, fill_value=0)
    result = {}
    for name, model in [
        (
            "xgboost",
            XGBRegressor(
                n_estimators=180,
                max_depth=4,
                learning_rate=0.07,
                random_state=42,
                n_jobs=2,
            ),
        ),
        (
            "catboost",
            CatBoostRegressor(
                iterations=180,
                depth=5,
                learning_rate=0.07,
                random_seed=42,
                thread_count=2,
                verbose=False,
                allow_writing_files=False,
            ),
        ),
    ]:
        model.fit(a, y)
        pred = model.predict(b)
        result[name] = {"test_mae": round(float(mean_absolute_error(target, pred)), 2)}
        if name == "catboost":
            values = model.get_feature_importance(
                Pool(b), type="ShapValues", thread_count=2
            )
            np.testing.assert_allclose(values.sum(axis=1), pred, rtol=1e-6)
            impact = dict(zip(NUMERIC, values[:, : len(NUMERIC)].T))
            impact["Neighborhood"] = values[:, len(NUMERIC) : -1].sum(axis=1)
            result[name]["mean_absolute_shap"] = {
                k: round(float(np.abs(v).mean()), 2) for k, v in impact.items()
            }
    return result


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
