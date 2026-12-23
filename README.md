# House Price Prediction

[Portfolio](https://amirnasresfahani01.github.io/amirnasresfahani01/) · [Interactive report](https://amirnasresfahani01.github.io/amirnasresfahani01/report-2.html) · [Download PDF](docs/project-report.pdf)

Estimate Ames home prices from six property features using Ridge regression and a median baseline.

[![Automated checks](https://github.com/amirnasresfahani01/house-price-prediction/actions/workflows/baseline.yml/badge.svg?branch=main)](https://github.com/amirnasresfahani01/house-price-prediction/actions/workflows/baseline.yml)

[Run locally](#run-the-regression-baseline) · [Evaluation protocol](#evaluation-protocol) · [Full report](docs/verified-baseline-evaluation.md) · [Notebook archive](#notebook-archive)

[![292 held-out homes   •   Mean absolute error in sale-price units. Median baseline 59,568.25, Ridge 22,331.01](assets/results-summary.svg)](docs/verified-baseline-evaluation.md)

Ridge reduced the average absolute error by 37,237.24 sale-price units on this split. The result does not establish accuracy in other housing markets.

## Boosted trees and SHAP

Use a **separate Python 3.12 environment** for this comparison. The older Ridge dependencies remain isolated.

```sh
python -m pip install -r requirements-trees.txt
python compare_trees.py
```

| Fixed test split | MAE in sale-price units |
| --- | ---: |
| XGBoost | 17,808.90 |
| CatBoost | 17,859.70 |

These recorded Windows results use 1,168 training homes, 292 test homes, seed 42 and the same six inputs as Ridge. The models use training-defined dummy columns. The small gap on this reused split cannot establish a dependable ranking.

CatBoost's native TreeSHAP values sum to each prediction with the base value included. The largest mean absolute contributions were above-ground living area (22,074.56) and overall quality (18,600.94). Neighborhood dummy contributions are summed per home before taking absolute values. These are associations learned by a model.

## Error distribution

Compare `median_absolute_error` and `p90_absolute_error` in the output. The latter estimates an error threshold exceeded by roughly one in ten test homes. Both use the same test split and sale-price units as MAE.

## Run the regression baseline

Supply at least seven rows with finite numeric sale prices. Six rows leave only four training examples after the 20% holdout, too few for five folds.


Use Python 3.12 in a local virtual environment and run:

```bash
python -m pip install -r requirements-baseline.txt
python -m src.train_model
```

The command trains a Ridge model and a median baseline on the same seeded
80/20 split. Imputation, scaling, and neighborhood encoding fit only on the
training split. It prints held-out MAE and RMSE in sale-price units without
loading or creating a serialized model. The printed baseline is separate
from the historical notebook results.

In the verified Windows run, Ridge reached MAE 22,330.84 and RMSE 36,453.10 on 292 held-out rows. The median baseline reached MAE 59,568.25 and RMSE 88,667.17 on the same split.

### Evaluation protocol

The fixed 80/20 split uses random seed 42. The training portion is evaluated with shuffled five-fold KFold cross-validation (seed 42). Each Ridge fold fits its own preprocessing pipeline; the held-out test portion is excluded from cross-validation. Both Ridge and the median baseline report mean validation MAE and RMSE alongside final held-out MAE and RMSE.

| JSON field | Meaning |
| --- | --- |
| `cv_mae_mean` | Mean validation absolute error across five training folds |
| `cv_rmse_mean` | Mean of the five validation RMSE values |
| `mae`, `rmse` | Errors on the independent test split |

Missing required columns or missing/non-numeric target values are rejected. The previously documented Windows figures are historical held-out results, not newly measured cross-validation results. See the [CI workflow](.github/workflows/baseline.yml) for automated execution.

### Verified Ubuntu evaluation

Source revision: [`c23fcd7`](https://github.com/amirnasresfahani01/house-price-prediction/commit/c23fcd77b406aa2287c6646789f1378332cbf135). The [Ubuntu CI job](https://github.com/amirnasresfahani01/house-price-prediction/actions/runs/47938978160/job/147047119856) completed successfully on 2026-12-07; all four unit tests passed. 1,168 training rows; 292 held-out rows.

| Metric | Median baseline | Ridge |
| --- | ---: | ---: |
| Mean CV MAE | 54586.14 | 22392.05 |
| Mean CV RMSE | 78860.09 | 36036.59 |
| Test MAE | 59568.25 | 22331.01 |
| Test RMSE | 88667.17 | 36453.25 |

Five-fold means are not confidence intervals. The single held-out split does not establish performance on other housing markets. Results are recorded from the cited Ubuntu execution and may vary slightly across environments. See the run for evidence rather than treating this table as a live status indicator.

### Visual evaluation

![Verified baseline evaluation](assets/verified-baseline-evaluation.svg)

[Read the visual evaluation report](docs/verified-baseline-evaluation.md).

## Notebook archive

<details>
<summary>Explore historical models, figures and notebook instructions</summary>

These earlier experiments use a separate workflow. Use the commands above to reproduce the baseline.

## Project Overview

This project demonstrates a complete **end-to-end data science workflow** for predicting house prices using the Ames Housing dataset.

![Historical notebook model comparison](assets/model_comparison.png)

*Historical notebook comparison; see the verified baseline evaluation for the current reproducible protocol.*

The goal of this project is to build machine learning models that can estimate the sale price of a house based on different property features such as living area, overall quality, garage size, and other housing characteristics.

The project follows a structured data science pipeline that includes:

* Data understanding
* Data cleaning and preprocessing
* Exploratory data analysis (EDA)
* Feature engineering
* Model training
* Model evaluation

This repository is designed to demonstrate practical data science skills and reproducible machine learning workflows.

---

## Dataset

The dataset used in this project is the **House Prices: Advanced Regression Techniques** dataset from Kaggle.

It contains detailed information about residential homes in Ames, Iowa, including numerous explanatory variables describing the houses.

Target variable:

SalePrice

The objective of the model is to predict this variable using the other available features.

---

## Project Structure

```

house-price-prediction

│

├── data
│   ├── raw
│   │   └── train.csv
│   │
│   └── processed
│       └── cleaned_train.csv

│
├── notebooks
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling.ipynb
│   └── 06_model_evaluation.ipynb

│
├── models
│   └── best_house_price_model.pkl

│
├── src

│
├── assets

│
├── requirements.txt

│
└── README.md
```
---

## Data Science Workflow

The project follows a typical machine learning workflow:

1. Data Understanding
   Initial inspection of the dataset structure, variables, and basic statistics.

2. Data Cleaning
   Handling missing values and removing features with excessive missing data.

3. Exploratory Data Analysis (EDA)
   Identifying relationships between variables and exploring the distribution of the target variable.

4. Feature Engineering
   Preparing the dataset for machine learning by separating features and target variables and building preprocessing pipelines.

5. Model Training
   Training multiple regression models using a consistent pipeline.

6. Model Evaluation
   Comparing model performance using multiple evaluation metrics and selecting the best-performing model.

---

## Machine Learning Models

Several regression models were trained and compared in this project:

* Linear Regression
* Ridge Regression
* Lasso Regression
* Random Forest Regressor
* Gradient Boosting Regressor

Each model was trained using a preprocessing pipeline to ensure consistent data transformation.

---

## Evaluation Metrics

Model performance was evaluated using the following metrics:

* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)
* R² Score

The model with the lowest RMSE was selected as the final model.

---

## Key Insights

Exploratory data analysis revealed several important features strongly correlated with house prices, including:

* Overall quality of the house
* Above-ground living area
* Garage capacity
* Total basement area

These variables showed strong predictive power for estimating house prices.

---

## Preprocessing Pipeline

A scikit-learn **Pipeline** was used to combine preprocessing and modeling steps.

Preprocessing includes:

* Median imputation for numerical features
* Most-frequent imputation for categorical features
* Standard scaling for numerical variables
* One-hot encoding for categorical variables

Using a pipeline ensures that preprocessing and modeling steps are applied consistently and reproducibly.

---

## Final Model

The best-performing model was saved for future predictions:

models/best_house_price_model.pkl

The historical serialized model is retained for reference. Pickle deserialization can execute arbitrary code; do not load untrusted model artifacts. Prefer the reproducible baseline below, which trains from source without loading a pickle.

---

## Technologies Used

This project was implemented using the following tools and libraries:

* Python
* Pandas
* NumPy
* Scikit-learn
* Matplotlib
* Seaborn
* Jupyter Notebook

---

## Future Improvements

Possible improvements to this project include:

* Hyperparameter tuning using GridSearchCV
* Cross-validation for more robust evaluation
* Feature selection techniques
* Model deployment using a web application

---

## Author

Amir Nasr Esfahani

</details>
