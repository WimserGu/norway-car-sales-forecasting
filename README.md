# Norway car sales forecasting

A leakage-safe, reproducible benchmark for monthly automobile sales forecasting in Norway.

The project revisits an earlier thesis experiment with a stricter evaluation protocol. Raw sales data is confidential and is never committed. The repository includes deterministic synthetic data with the same schema so the complete workflow can be inspected and executed on a clean clone.

## Experiment design

- Development period: January 2018 to December 2024
- Locked holdout: January 2025 to December 2025
- Forecast horizons: 1, 3, 6, and 9 months
- Models: seasonal naive, ETS, SARIMA, ridge regression, and histogram gradient boosting
- Metrics: RMSE and MAE
- Statistical comparisons: horizon-aware Diebold-Mariano tests and a Friedman test

Predictor lags are declared before evaluation. Hyperparameters are selected only within the development period using time-series splits. The final holdout is not used for feature selection or tuning. See the [experiment design](docs/experiment_design.md) for details.

## Quick start

Create an environment and install the pinned dependencies:

```bash
python -m venv .venv
python -m pip install -r requirements.txt
```

Regenerate the deterministic synthetic data:

```bash
python src/generate_public_sample.py
```

Run the public experiment:

```bash
python src/forecast_pipeline.py --config config/public_sample_experiment.json
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Private experiment

The private workflow expects:

- `Norway_monthly_car_sale.xlsx`, sheet `Sheet2`, with columns `Brand`, `Sales`, and `date`
- `indicators/All_indicators.xlsx`, with a monthly `Month` column

Create a local config that Git will ignore:

```powershell
Copy-Item config/private_experiment.example.json config/private_experiment.json
python src/forecast_pipeline.py --config config/private_experiment.json
```

The private run writes detailed outputs to `results/private/`, which is also ignored.

## Results

On the confidential 2025 holdout, ETS had the best mean RMSE across the 56 brand-horizon cells:

| Model | Mean RMSE | Mean MAE | Mean RMSE rank |
|---|---:|---:|---:|
| ETS | 481.61 | 338.15 | 2.29 |
| HGB | 501.27 | 360.82 | 2.70 |
| SARIMA | 507.23 | 358.24 | 3.11 |
| Seasonal naive | 512.32 | 367.50 | 3.98 |
| Ridge | 513.60 | 363.19 | 2.93 |

The Friedman test across all cells returned `p = 3.72e-07`. These aggregate values do not expose monthly sales observations. See the [results summary](docs/results_summary.md) and public-safe CSV files under `results/public/`.

## Repository layout

```text
config/          Experiment configurations
data/public/     Deterministic synthetic data
docs/            Methodology and result notes
results/public/  Synthetic outputs and private-data aggregate metrics
src/             Data generation and forecasting pipeline
tests/           Automated leakage and data-contract checks
```

## Data privacy

Do not commit raw sales data, private model predictions, or files from `results/private/`. The ignore rules cover the expected local paths, and contributors should review staged files before every commit.

## License

Code is released under the [MIT License](LICENSE). Synthetic sample data is provided for demonstration and testing only.
