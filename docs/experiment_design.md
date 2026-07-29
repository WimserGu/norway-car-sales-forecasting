# Experiment design

This repository separates a corrected thesis replication from a methodological extension. Both use the same locked evaluation protocol.

## Key corrections

1. No inverse `R^2`
- Hyperparameter tuning uses holdout RMSE only.
- Final reporting uses RMSE and MAE on the 2025 holdout.

2. No full-sample lag selection
- The public pipeline uses a pre-declared lag set: `1, 2, 3, 6, 12`.
- This avoids feature engineering that looks into the final evaluation period.

3. No interpolated quarterly predictors
- The experiment only uses monthly indicators from `All_indicators.xlsx`.
- This removes the earlier interpolation concern and aligns predictor frequency with the target frequency.

4. Clean train / tune / test separation
- Development period: January 2018 to December 2024.
- Final holdout: January 2025 to December 2025.
- Direct multivariate models are tuned only on the development period with time-series splits.
- The 2025 holdout is untouched until final scoring.

5. Public reproducibility without private sales
- The private Excel sales file is excluded from Git.
- A synthetic sample sales file with the same schema is included so others can run the full pipeline.

## Track 1: corrected thesis replication

- `naive`: last observation carried forward
- `drift`: random walk with drift
- `ets`: ETS family selected on development AIC
- `arima`: constrained seasonal/non-seasonal ARIMA candidate grid selected on development AIC
- `lstm`: single-layer PyTorch LSTM with a 12-month input sequence and development-only early stopping
- `xgboost`: direct multi-horizon XGBoost using declared target and macroeconomic lags
- `arima_xgboost`: constrained ARIMA forecast plus an XGBoost correction trained on rolling-origin ARIMA errors

The LSTM sequence contains log sales, month sine/cosine terms, and macroeconomic variables delayed by at least one month. XGBoost and the hybrid use sales lags `1, 2, 3, 6, 12`, macroeconomic lags `1, 2, 3, 6, 12`, calendar terms, and a deterministic time index.

The original thesis used R/fable for statistical models and Keras for LSTM. The corrected replication uses statsmodels and PyTorch, so it reproduces model families and experimental roles rather than the original software stack line by line.

## Track 2: methodological extension

- `seasonal_naive`: seasonal baseline
- `ets`: additive ETS family selected by development AIC
- `sarima`: compact seasonal ARIMA grid selected by development AIC
- `ridge`: direct multi-horizon regularized linear regression
- `hgb`: direct multi-horizon histogram gradient boosting

## Evaluation

- Monthly expanding-origin forecasts for holdout targets in 2025
- Separate evaluation for horizons `1, 3, 6, 9`
- Pairwise Diebold-Mariano tests against each track's designated naive benchmark
- Friedman test across brand-horizon RMSE cells

## Why LSTM was removed

LSTM remains in the corrected replication because it is part of the thesis model set. It is not included in the methodological extension because the updated panel remains small at the single-brand level and the neural estimates have high variance.
