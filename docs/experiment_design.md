# Experiment redesign

This repository uses a stricter forecasting protocol than the original thesis draft.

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

## Models

- `seasonal_naive`: baseline
- `ets`: additive ETS family selected by development AIC
- `sarima`: compact seasonal ARIMA grid selected by development AIC
- `ridge`: direct multi-horizon regularized linear regression
- `hgb`: direct multi-horizon histogram gradient boosting

## Evaluation

- Monthly expanding-origin forecasts for holdout targets in 2025
- Separate evaluation for horizons `1, 3, 6, 9`
- Pairwise Diebold-Mariano tests against `seasonal_naive`
- Friedman test across brand-horizon RMSE cells

## Why LSTM was removed

The updated panel remains small at the single-brand level. A simpler, auditable tabular setup is more defensible for a public reproducibility repository than a high-variance neural model on fewer than 100 monthly observations per brand.
