"""Train and evaluate a reproducible Ames housing baseline."""
import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["OverallQual", "GrLivArea", "GarageCars", "YearBuilt", "TotalBsmtSF"]
CATEGORICAL = ["Neighborhood"]
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


def evaluate(data: pd.DataFrame) -> dict:
    required = NUMERIC + CATEGORICAL + ["SalePrice"]
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")
    if data["SalePrice"].isna().any() or not pd.api.types.is_numeric_dtype(data["SalePrice"]):
        raise ValueError("SalePrice must contain numeric, nonmissing values")
    if data["SalePrice"].isin([float("inf"), float("-inf")]).any():
        raise ValueError("SalePrice must contain finite values")
    if len(data) < 7:
        raise ValueError("At least 7 rows are needed for five training folds after holdout")
    features = data[NUMERIC + CATEGORICAL]
    target = data["SalePrice"]
    x_train, x_test, y_train, y_test = train_test_split(
        features, target, test_size=0.2, random_state=42
    )
    preprocessing = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("categorical", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore"),
        ), CATEGORICAL),
    ])
    report = {"train_rows": len(x_train), "test_rows": len(x_test)}
    for name, model in {
        "median": DummyRegressor(strategy="median"),
        "ridge": make_pipeline(preprocessing, Ridge()),
    }.items():
        cv = cross_validate(model, x_train, y_train, cv=KFold(n_splits=5, shuffle=True, random_state=42),
                            scoring={"mae": "neg_mean_absolute_error", "rmse": "neg_root_mean_squared_error"}, error_score="raise")
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        report[name] = {
            "cv_mae_mean": round(-cv["test_mae"].mean(), 2),
            "cv_rmse_mean": round(-cv["test_rmse"].mean(), 2),
            "mae": round(mean_absolute_error(y_test, prediction), 2),
            "rmse": round(mean_squared_error(y_test, prediction) ** 0.5, 2),
        }
        errors = abs(y_test - prediction)
        report[name]["median_absolute_error"] = round(float(errors.median()), 2)
        report[name]["p90_absolute_error"] = round(float(errors.quantile(0.9)), 2)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.data)), indent=2))


if __name__ == "__main__":
    main()
