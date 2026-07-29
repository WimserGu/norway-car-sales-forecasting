# Methodological extension: 2025 holdout summary

This note summarizes the latest private-data run without exposing raw sales values.

## Evaluation window

- Development window: January 2018 to December 2024
- Final holdout: January 2025 to December 2025
- Brands: 14
- Horizons: 1, 3, 6, 9 months

## Overall ranking by mean RMSE

1. `ets`: 481.61
2. `hgb`: 501.27
3. `sarima`: 507.23
4. `seasonal_naive`: 512.32
5. `ridge`: 513.60

## Additional evidence

- `ets` is the best model in 28 of the 56 brand-horizon cells.
- `hgb` is best in 9 cells.
- `ridge` is best in 9 cells.
- `seasonal_naive` is best in 6 cells.
- `sarima` is best in 4 cells.

## Statistical comparison

- Friedman test across the 56 brand-horizon RMSE cells:
  - statistic: `35.47`
  - p-value: `3.72e-07`

- Diebold-Mariano wins against `seasonal_naive` at `p < 0.05`:
  - `ets`: 4 cells
  - `ridge`: 4 cells
  - `sarima`: 3 cells
  - `hgb`: 3 cells

The Diebold-Mariano tests use squared-error loss, a horizon-aware Newey-West long-run variance estimate, and the Harvey small-sample correction.

## Public-safe artifacts

- `results/public/2025_private_overall_summary.csv`
- `results/public/2025_private_friedman_test.csv`
- `results/public/2025_private_public_metrics.csv`
- `results/public/2025_private_dm_tests.csv`
