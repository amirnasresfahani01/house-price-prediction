# House Price Prediction

[Portfolio](https://amirnasresfahani01.github.io/amirnasresfahani01/) · [Interactive report](https://amirnasresfahani01.github.io/amirnasresfahani01/report-2.html) · [Download PDF](docs/project-report.pdf)

**How much do six basic features tell us about a home's price?** This project compares Ridge regression and boosted trees with a median baseline on the Ames housing data, then uses SHAP to see what the tree model relies on.

[![Automated checks](https://github.com/amirnasresfahani01/house-price-prediction/actions/workflows/baseline.yml/badge.svg?branch=main)](https://github.com/amirnasresfahani01/house-price-prediction/actions/workflows/baseline.yml)

[Run locally](#run-the-regression-baseline) · [Evaluation protocol](#evaluation-protocol) · [Full report](docs/verified-baseline-evaluation.md) · [Notebook archive](docs/notebook-archive.md)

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

To use your own data, supply at least seven rows with finite numeric sale prices. Six rows leave only four training examples after the 20% holdout, too few for five folds.

Run the tests with:

```bash
python -B -m unittest discover -s tests -v
```

### Evaluation protocol

Both models share one fixed 80/20 split (seed 42). Five-fold cross-validation uses only the training part.

<details>
<summary>Evaluation protocol and verified Ubuntu run</summary>

The fixed 80/20 split uses random seed 42. The training portion is evaluated with shuffled five-fold KFold cross-validation (seed 42). Each Ridge fold fits its own preprocessing pipeline; the held-out test portion is excluded from cross-validation. Both Ridge and the median baseline report mean validation MAE and RMSE alongside final held-out MAE and RMSE.

| JSON field | Meaning |
| --- | --- |
| `cv_mae_mean` | Mean validation absolute error across five training folds |
| `cv_rmse_mean` | Mean of the five validation RMSE values |
| `mae`, `rmse` | Errors on the independent test split |

Missing required columns or missing/non-numeric target values are rejected. The previously documented Windows figures are historical held-out results, not newly measured cross-validation results. See the [CI workflow](.github/workflows/baseline.yml) for automated execution.

**Verified Ubuntu evaluation**

Source revision: [`c23fcd7`](https://github.com/amirnasresfahani01/house-price-prediction/commit/c23fcd77b406aa2287c6646789f1378332cbf135). The [Ubuntu CI job](https://github.com/amirnasresfahani01/house-price-prediction/actions/runs/47938978160/job/147047119856) completed successfully on 2026-12-07; all four unit tests passed. 1,168 training rows; 292 held-out rows.

| Metric | Median baseline | Ridge |
| --- | ---: | ---: |
| Mean CV MAE | 54586.14 | 22392.05 |
| Mean CV RMSE | 78860.09 | 36036.59 |
| Test MAE | 59568.25 | 22331.01 |
| Test RMSE | 88667.17 | 36453.25 |

Five-fold means are not confidence intervals. The single held-out split does not establish performance on other housing markets. Results are recorded from the cited Ubuntu execution and may vary slightly across environments. See the run for evidence rather than treating this table as a live status indicator.

</details>

### Visual evaluation

![Verified baseline evaluation](assets/verified-baseline-evaluation.svg)

[Read the visual evaluation report](docs/verified-baseline-evaluation.md).

## Limitations

- One city and one fixed split. The errors do not carry over to other housing markets.
- The same test split was used for Ridge and the tree models, so small gaps between them are not a reliable ranking.
- SHAP values explain what the model learned, not what causes prices to change.

## Notebook archive

Six earlier [notebooks](notebooks) cover cleaning, exploration and a comparison of five regression models. Their workflow is described in the [notebook archive](docs/notebook-archive.md).

**Author:** [Amir Nasr Esfahani](https://github.com/amirnasresfahani01) · [Citation](CITATION.cff)

The code is under the [MIT licence](LICENSE). The licence does not cover the housing dataset in `data/`.
