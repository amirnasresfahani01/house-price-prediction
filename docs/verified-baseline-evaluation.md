# Verified baseline evaluation

![Verified model evaluation](../assets/verified-baseline-evaluation.svg)

Source revision: `c23fcd7`. [Recorded Ubuntu CI job](https://github.com/amirnasresfahani01/house-price-prediction/actions/runs/47938978160/job/147047119856).

| Metric | Median baseline | Ridge |
| --- | ---: | ---: |
| CV MAE | 54586.14 | 22392.05 |
| CV RMSE | 78860.09 | 36036.59 |
| Test MAE | 59568.25 | 22331.01 |
| Test RMSE | 88667.17 | 36453.25 |

Ridge reduced held-out MAE by 62.51% and RMSE by 58.89% relative to the median baseline (computed from the recorded rounded metrics). The five-fold means and held-out errors agree in direction. This is a fixed-split comparison, not external-market validation.

The figure is based on the rounded metrics already recorded in the README from the cited CI job, not a new training run. Cross-validation used training-only preprocessing and the held-out split was excluded. See the README for the full protocol and limitations.
