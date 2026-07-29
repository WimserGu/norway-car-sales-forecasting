# Corrected thesis replication: 2025 holdout

This track preserves the seven model families from the thesis while correcting leakage, tuning, regressor-definition, and forecast-comparison issues.

## Evaluation

- Development window: January 2018 to December 2024
- Locked holdout: January 2025 to December 2025
- Brands: 14
- Horizons: 1, 3, 6, and 9 months
- Holdout observations per brand-horizon-model: 12

## Aggregate results

| Model | Mean RMSE | Mean MAE | Mean RMSE rank | Best cells |
|---|---:|---:|---:|---:|
| ETS | 481.61 | 338.15 | 3.13 | 19 |
| ARIMA | 500.36 | 357.85 | 4.02 | 0 |
| XGBoost | 505.08 | 360.77 | 3.84 | 10 |
| ARIMA-XGBoost | 510.10 | 379.15 | 3.61 | 12 |
| Naive | 514.78 | 373.65 | 3.88 | 8 |
| Drift | 518.53 | 378.95 | 4.50 | 3 |
| LSTM | 549.40 | 397.05 | 5.04 | 4 |

Mean RMSE and mean rank answer different questions. ARIMA has the second-lowest mean RMSE but does not win an individual brand-horizon cell; the hybrid has a better mean rank and wins 12 cells, despite a higher average RMSE.

## Statistical comparison

The Friedman test across the 56 brand-horizon cells gives:

- statistic: `27.41`
- p-value: `1.21e-04`

Significant Diebold-Mariano comparisons against the naive benchmark at `p < 0.05`:

- ETS: 3 cells
- ARIMA: 2 cells
- XGBoost: 2 cells
- ARIMA-XGBoost: 1 cell
- Drift: 0 cells
- LSTM: 0 cells

The limited DM significance is important: many apparent rank differences are not individually distinguishable from noise with only 12 holdout months.

## Interpretation

The corrected replication does not reproduce a general advantage for LSTM or the hybrid model. ETS is strongest overall on the updated data. XGBoost and the hybrid remain competitive for some brand-horizon combinations, but their gains are heterogeneous.

This should be presented as an updated empirical finding, not as evidence that the thesis was "wrong." The data window, brand set, predictor set, leakage controls, and evaluation design all differ from the original 2018-2023 experiment.
