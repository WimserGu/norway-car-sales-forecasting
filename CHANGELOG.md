# Changelog

## 0.2.0 - 2026-07-29

- Added a corrected replication track with all seven thesis model families.
- Added explicit regressors for XGBoost, LSTM, and the ARIMA-XGBoost hybrid.
- Added constrained ARIMA estimation and rolling-origin hybrid residual targets.
- Added per-brand checkpoints and resumable replication runs.
- Published separate replication and methodological-extension results.

## 0.1.0 - 2026-07-28

- Rebuilt the experiment around a locked 2025 holdout.
- Removed full-sample cross-correlation lag selection.
- Replaced inverse R-squared tuning with RMSE.
- Added seasonal naive, ETS, SARIMA, ridge, and histogram gradient boosting models.
- Added horizon-aware Diebold-Mariano tests and a Friedman comparison.
- Added deterministic synthetic data, automated tests, and CI.
- Excluded confidential sales data and detailed private predictions from version control.
