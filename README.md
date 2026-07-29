# Norway car sales forecasting

A leakage-safe replication and methodological extension of a master's thesis on monthly automobile sales forecasting in Norway.

Raw sales data is confidential and is never committed. The repository includes deterministic synthetic data with the same schema so both workflows can be inspected and executed on a clean clone.

## Two research tracks

### 1. Corrected thesis replication

This track preserves the model families used in the thesis:

- Naive
- Random walk with drift
- ETS
- ARIMA
- LSTM
- XGBoost
- ARIMA-XGBoost hybrid

The replication corrects the evaluation issues identified after the thesis: all feature construction is training-window safe, regressors are explicit, tuning minimizes RMSE, and the 2025 holdout remains untouched until final evaluation.

This is a model-family replication rather than a bit-for-bit software reproduction. The thesis used R/fable and Keras; the corrected runner uses statsmodels, XGBoost, and a single-layer PyTorch LSTM while preserving the original model roles.

### 2. Methodological extension

This track asks whether simpler, lower-variance models are more suitable for fewer than 100 monthly observations per brand:

- Seasonal naive
- ETS
- SARIMA
- Ridge regression
- Histogram gradient boosting

The two tracks are complementary. The first establishes fidelity to the thesis; the second documents how the experimental design was reconsidered after peer-review feedback.

## Experiment design

- Development period: January 2018 to December 2024
- Locked holdout: January 2025 to December 2025
- Forecast horizons: 1, 3, 6, and 9 months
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

Run the public methodological extension:

```bash
python src/forecast_pipeline.py --config config/public_sample_experiment.json
```

Install the optional replication dependencies and run the thesis models:

```bash
python -m pip install -r requirements-replication.txt
python src/thesis_replication.py --config config/public_thesis_replication.json
```

Run the tests:

```bash
python -m unittest discover -s tests -v
```

## Private experiment

The private workflow expects:

- `Norway_monthly_car_sale.xlsx`, sheet `Sheet2`, with columns `Brand`, `Sales`, and `date`
- `indicators/All_indicators.xlsx`, with a monthly `Month` column

Create local configs that Git will ignore:

```powershell
Copy-Item config/private_experiment.example.json config/private_experiment.json
Copy-Item config/private_thesis_replication.example.json config/private_thesis_replication.json
python src/forecast_pipeline.py --config config/private_experiment.json
python src/thesis_replication.py --config config/private_thesis_replication.json
```

Use `--resume` with the replication command to continue from the last completed brand after an interruption. Private runs write detailed outputs to `results/private/`, which is ignored.

## Results

### Corrected thesis replication

On the confidential 2025 holdout, the original thesis model families produced:

| Model | Mean RMSE | Mean MAE | Mean RMSE rank |
|---|---:|---:|---:|
| ETS | 481.61 | 338.15 | 3.13 |
| ARIMA | 500.36 | 357.85 | 4.02 |
| XGBoost | 505.08 | 360.77 | 3.84 |
| ARIMA-XGBoost | 510.10 | 379.15 | 3.61 |
| Naive | 514.78 | 373.65 | 3.88 |
| Drift | 518.53 | 378.95 | 4.50 |
| LSTM | 549.40 | 397.05 | 5.04 |

The Friedman test across 56 brand-horizon cells returned `p = 1.21e-04`. ETS ranked first in 19 cells, the hybrid in 12, and XGBoost in 10. See the [thesis replication results](docs/thesis_replication_results.md).

### Methodological extension

The extension models produced:

| Model | Mean RMSE | Mean MAE | Mean RMSE rank |
|---|---:|---:|---:|
| ETS | 481.61 | 338.15 | 2.29 |
| HGB | 501.27 | 360.82 | 2.70 |
| SARIMA | 507.23 | 358.24 | 3.11 |
| Seasonal naive | 512.32 | 367.50 | 3.98 |
| Ridge | 513.60 | 363.19 | 2.93 |

The extension Friedman test returned `p = 3.72e-07`. See the [extension results](docs/results_summary.md).

All published private-data outputs are aggregate metrics. They do not contain monthly actual sales or individual predictions.

## Repository layout

```text
config/          Replication and extension configurations
data/public/     Deterministic synthetic data
docs/            Methodology and result notes
results/public/  Synthetic outputs and private-data aggregate metrics
src/             Replication, extension, and sample-data pipelines
tests/           Automated leakage and data-contract checks
```

## Data privacy

Do not commit raw sales data, private model predictions, or files from `results/private/`. The ignore rules cover the expected local paths, and contributors should review staged files before every commit.

## License

Code is released under the [MIT License](LICENSE). Synthetic sample data is provided for demonstration and testing only.
