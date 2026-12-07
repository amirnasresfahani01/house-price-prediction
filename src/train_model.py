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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["OverallQual", "GrLivArea", "GarageCars", "YearBuilt", "TotalBsmtSF"]
CATEGORICAL = ["Neighborhood"]
DEFAULT_DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "train.csv"


def evaluate(data: pd.DataFrame) -> dict:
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
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        report[name] = {
            "mae": round(mean_absolute_error(y_test, prediction), 2),
            "rmse": round(mean_squared_error(y_test, prediction) ** 0.5, 2),
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    print(json.dumps(evaluate(pd.read_csv(args.data)), indent=2))


if __name__ == "__main__":
    main()
