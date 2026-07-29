from __future__ import annotations

import argparse
import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from statsmodels.tsa.statespace.sarimax import SARIMAX

try:
    from src.forecast_pipeline import (
        ExperimentConfig,
        build_direct_dataset,
        diebold_mariano,
        fit_ets_config,
        fit_predict_ets,
        load_config,
        load_private_dataset,
        rmse,
        summarise_results,
        validate_panel,
    )
except ModuleNotFoundError:
    from forecast_pipeline import (
        ExperimentConfig,
        build_direct_dataset,
        diebold_mariano,
        fit_ets_config,
        fit_predict_ets,
        load_config,
        load_private_dataset,
        rmse,
        summarise_results,
        validate_panel,
    )


warnings.filterwarnings("ignore")


@dataclass(frozen=True)
class ReplicationSettings:
    xgb_grid: list[dict[str, Any]]
    lstm_units: int
    lstm_learning_rate: float
    lstm_epochs: int
    lstm_patience: int
    lstm_batch_size: int
    lstm_lookback: int
    random_seed: int


def load_replication_config(config_path: Path) -> tuple[ExperimentConfig, ReplicationSettings]:
    base_config = load_config(config_path)
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    lstm = raw["lstm"]
    return base_config, ReplicationSettings(
        xgb_grid=list(raw["xgb_grid"]),
        lstm_units=int(lstm["units"]),
        lstm_learning_rate=float(lstm["learning_rate"]),
        lstm_epochs=int(lstm["epochs"]),
        lstm_patience=int(lstm["patience"]),
        lstm_batch_size=int(lstm["batch_size"]),
        lstm_lookback=int(lstm["lookback"]),
        random_seed=int(raw.get("random_seed", 42)),
    )


def require_replication_dependencies() -> tuple[Any, Any, Any]:
    try:
        from xgboost import XGBRegressor
    except ImportError as exc:
        raise RuntimeError(
            "XGBoost is required. Install requirements-replication.txt."
        ) from exc

    try:
        import torch
        from torch import nn
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required. Install requirements-replication.txt."
        ) from exc

    return XGBRegressor, torch, nn


def naive_predict(series: pd.Series, origin_month: pd.Timestamp) -> float:
    return float(series.loc[origin_month])


def drift_predict(series: pd.Series, origin_month: pd.Timestamp, horizon: int) -> float:
    train = series.loc[series.index <= origin_month]
    if len(train) < 2:
        return float(train.iloc[-1])
    slope = (float(train.iloc[-1]) - float(train.iloc[0])) / (len(train) - 1)
    return float(max(float(train.iloc[-1]) + horizon * slope, 0.0))


def fit_arima_config(series: pd.Series, config: ExperimentConfig) -> dict[str, Any]:
    best: dict[str, Any] | None = None
    best_aic = float("inf")
    y = np.log1p(series.to_numpy())
    for candidate in config.sarima_grid:
        try:
            fitted = SARIMAX(
                y,
                order=tuple(candidate["order"]),
                seasonal_order=tuple(candidate["seasonal_order"]),
                trend=candidate["trend"],
                enforce_stationarity=True,
                enforce_invertibility=True,
            ).fit(disp=False)
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best = dict(candidate)
        except Exception:
            continue
    if best is None:
        raise ValueError("Constrained ARIMA configuration search failed.")
    return {**best, "aic": best_aic}


def fit_predict_arima(
    series: pd.Series,
    origin_month: pd.Timestamp,
    horizon: int,
    params: dict[str, Any],
) -> float:
    train = series.loc[series.index <= origin_month]
    fitted = SARIMAX(
        np.log1p(train.to_numpy()),
        order=tuple(params["order"]),
        seasonal_order=tuple(params["seasonal_order"]),
        trend=params["trend"],
        enforce_stationarity=True,
        enforce_invertibility=True,
    ).fit(disp=False)
    prediction = float(np.expm1(fitted.forecast(horizon)[-1]))
    return max(prediction, 0.0)


def feature_columns(direct_df: pd.DataFrame) -> list[str]:
    excluded = {
        "Month",
        "target_month",
        "target",
        "Sales",
        "arima_base_forecast",
        "residual_target",
    }
    return [column for column in direct_df.columns if column not in excluded]


def make_xgb(params: dict[str, Any], seed: int) -> Any:
    XGBRegressor, _, _ = require_replication_dependencies()
    return XGBRegressor(
        objective="reg:squarederror",
        n_estimators=int(params["n_estimators"]),
        learning_rate=float(params["learning_rate"]),
        max_depth=int(params["max_depth"]),
        min_child_weight=float(params["min_child_weight"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        reg_lambda=float(params["reg_lambda"]),
        random_state=seed,
        n_jobs=1,
    )


def tune_xgb(
    direct_df: pd.DataFrame,
    config: ExperimentConfig,
    settings: ReplicationSettings,
    target_column: str = "target",
) -> dict[str, Any]:
    dev = direct_df.loc[direct_df["target_month"] <= pd.Timestamp(config.train_end)].copy()
    dev = dev.replace([np.inf, -np.inf], np.nan)
    dev = dev.dropna(subset=[target_column])
    columns = feature_columns(direct_df)
    X = dev[columns]
    y = dev[target_column].to_numpy()
    if target_column == "target":
        y = np.log1p(y)

    splitter = TimeSeriesSplit(n_splits=min(4, max(2, len(dev) // 12)))
    best_params: dict[str, Any] | None = None
    best_score = float("inf")

    for params in settings.xgb_grid:
        scores = []
        for train_idx, valid_idx in splitter.split(X):
            model = Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("xgb", make_xgb(params, settings.random_seed)),
                ]
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            pred = model.predict(X.iloc[valid_idx])
            if target_column == "target":
                pred = np.expm1(pred)
            scores.append(rmse(dev[target_column].iloc[valid_idx].to_numpy(), pred))
        score = float(np.mean(scores))
        if score < best_score:
            best_score = score
            best_params = dict(params)

    if best_params is None:
        raise ValueError("XGBoost tuning failed.")
    return {**best_params, "cv_rmse": best_score}


def fit_predict_xgb(
    direct_df: pd.DataFrame,
    origin_month: pd.Timestamp,
    params: dict[str, Any],
    settings: ReplicationSettings,
    target_column: str = "target",
) -> float:
    columns = feature_columns(direct_df)
    clean = direct_df.replace([np.inf, -np.inf], np.nan)
    train = clean.loc[clean["target_month"] <= origin_month].dropna(subset=[target_column])
    test = clean.loc[clean["Month"] == origin_month, columns]
    if train.empty or test.empty:
        return float("nan")

    y = train[target_column].to_numpy()
    if target_column == "target":
        y = np.log1p(y)
    model = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("xgb", make_xgb(params, settings.random_seed)),
        ]
    )
    model.fit(train[columns], y)
    pred = float(model.predict(test)[0])
    if target_column == "target":
        pred = float(np.expm1(pred))
    return pred


def build_lstm_dataset(
    brand_df: pd.DataFrame,
    config: ExperimentConfig,
    horizon: int,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    frame = brand_df.sort_values("Month").reset_index(drop=True).copy()
    month = frame["Month"].dt.month.to_numpy()
    feature_frame = pd.DataFrame(
        {
            "log_sales": np.log1p(frame["Sales"].to_numpy()),
            "month_sin": np.sin(2 * np.pi * month / 12),
            "month_cos": np.cos(2 * np.pi * month / 12),
        }
    )
    for column in config.exog_columns:
        feature_frame[column] = frame[column].shift(1)

    sequences: list[np.ndarray] = []
    targets: list[float] = []
    origins: list[np.datetime64] = []
    target_months: list[np.datetime64] = []
    for origin_idx in range(lookback - 1, len(frame) - horizon):
        window = feature_frame.iloc[origin_idx - lookback + 1 : origin_idx + 1].to_numpy(dtype=np.float32)
        if not np.isfinite(window).all():
            continue
        sequences.append(window)
        targets.append(float(frame.loc[origin_idx + horizon, "Sales"]))
        origins.append(frame.loc[origin_idx, "Month"].to_datetime64())
        target_months.append(frame.loc[origin_idx + horizon, "Month"].to_datetime64())

    return (
        np.stack(sequences),
        np.asarray(targets, dtype=np.float32),
        np.asarray(origins),
        np.asarray(target_months),
    )


def fit_predict_lstm(
    sequences: np.ndarray,
    targets: np.ndarray,
    origins: np.ndarray,
    target_months: np.ndarray,
    origin_month: pd.Timestamp,
    settings: ReplicationSettings,
) -> float:
    _, torch, nn = require_replication_dependencies()
    torch.set_num_threads(1)
    torch.manual_seed(settings.random_seed)
    np.random.seed(settings.random_seed)

    origin64 = origin_month.to_datetime64()
    train_mask = target_months <= origin64
    test_idx = np.flatnonzero(origins == origin64)
    if train_mask.sum() < 20 or len(test_idx) != 1:
        return float("nan")

    X_train = sequences[train_mask].astype(np.float32)
    y_train = np.log1p(targets[train_mask]).astype(np.float32)
    X_test = sequences[test_idx].astype(np.float32)

    feature_mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    feature_std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0)
    feature_std[feature_std < 1e-6] = 1.0
    X_train = (X_train - feature_mean) / feature_std
    X_test = (X_test - feature_mean) / feature_std

    y_mean = float(y_train.mean())
    y_std = float(y_train.std()) or 1.0
    y_train_scaled = (y_train - y_mean) / y_std

    class LSTMRegressor(nn.Module):
        def __init__(self, input_size: int, hidden_size: int) -> None:
            super().__init__()
            self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.output = nn.Linear(hidden_size, 1)

        def forward(self, values: Any) -> Any:
            encoded, _ = self.lstm(values)
            return self.output(encoded[:, -1, :]).squeeze(-1)

    model = LSTMRegressor(X_train.shape[-1], settings.lstm_units)
    optimizer = torch.optim.Adam(model.parameters(), lr=settings.lstm_learning_rate)
    loss_fn = nn.MSELoss()

    validation_size = max(4, int(len(X_train) * 0.2))
    split = len(X_train) - validation_size
    train_x = torch.from_numpy(X_train[:split])
    train_y = torch.from_numpy(y_train_scaled[:split])
    valid_x = torch.from_numpy(X_train[split:])
    valid_y = torch.from_numpy(y_train_scaled[split:])

    best_state: dict[str, Any] | None = None
    best_loss = float("inf")
    stale_epochs = 0
    for _ in range(settings.lstm_epochs):
        model.train()
        order = torch.randperm(len(train_x))
        for start in range(0, len(train_x), settings.lstm_batch_size):
            batch = order[start : start + settings.lstm_batch_size]
            optimizer.zero_grad()
            loss = loss_fn(model(train_x[batch]), train_y[batch])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            validation_loss = float(loss_fn(model(valid_x), valid_y).item())
        if validation_loss < best_loss - 1e-6:
            best_loss = validation_loss
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= settings.lstm_patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        scaled_prediction = float(model(torch.from_numpy(X_test)).item())
    return float(max(np.expm1(scaled_prediction * y_std + y_mean), 0.0))


def rolling_arima_forecasts(
    series: pd.Series,
    direct_df: pd.DataFrame,
    horizon: int,
    params: dict[str, Any],
) -> pd.DataFrame:
    result = direct_df.copy()
    forecasts = []
    for origin_month in result["Month"]:
        if origin_month not in series.index or len(series.loc[series.index <= origin_month]) < 24:
            forecasts.append(float("nan"))
            continue
        try:
            forecast = fit_predict_arima(series, origin_month, horizon, params)
            forecasts.append(forecast if np.isfinite(forecast) else float("nan"))
        except Exception:
            forecasts.append(float("nan"))
    result["arima_base_forecast"] = forecasts
    result["residual_target"] = result["target"] - result["arima_base_forecast"]
    return result


def evaluate_brand(
    brand: str,
    panel: pd.DataFrame,
    config: ExperimentConfig,
    settings: ReplicationSettings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    brand_df = panel.loc[panel["Brand"] == brand].sort_values("Month").copy()
    series = brand_df.set_index("Month")["Sales"].asfreq("MS")
    dev_series = series.loc[series.index <= pd.Timestamp(config.train_end)]
    ets_params = fit_ets_config(dev_series, config)
    arima_params = fit_arima_config(dev_series, config)

    metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    dm_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = [
        {"Brand": brand, "Model": "ets", **ets_params},
        {"Brand": brand, "Model": "arima", **arima_params},
    ]

    holdout_months = pd.date_range(config.holdout_start, config.holdout_end, freq="MS")
    model_names = ["naive", "drift", "ets", "arima", "lstm", "xgboost", "arima_xgboost"]

    for horizon in config.horizons:
        direct_df = build_direct_dataset(brand_df, config, horizon)
        xgb_params = tune_xgb(direct_df, config, settings)
        hybrid_df = rolling_arima_forecasts(series, direct_df, horizon, arima_params)
        hybrid_params = tune_xgb(
            hybrid_df,
            config,
            settings,
            target_column="residual_target",
        )
        sequences, sequence_targets, sequence_origins, sequence_target_months = build_lstm_dataset(
            brand_df,
            config,
            horizon,
            settings.lstm_lookback,
        )
        tuning_rows.extend(
            [
                {"Brand": brand, "Horizon": horizon, "Model": "xgboost", **xgb_params},
                {"Brand": brand, "Horizon": horizon, "Model": "arima_xgboost", **hybrid_params},
                {
                    "Brand": brand,
                    "Horizon": horizon,
                    "Model": "lstm",
                    "units": settings.lstm_units,
                    "learning_rate": settings.lstm_learning_rate,
                    "epochs": settings.lstm_epochs,
                    "lookback": settings.lstm_lookback,
                },
            ]
        )

        actuals: list[float] = []
        forecasts: dict[str, list[float]] = {name: [] for name in model_names}
        for target_month in holdout_months:
            origin_month = target_month - pd.DateOffset(months=horizon)
            actual = float(series.loc[target_month])
            arima_forecast = fit_predict_arima(series, origin_month, horizon, arima_params)
            residual_correction = fit_predict_xgb(
                hybrid_df,
                origin_month,
                hybrid_params,
                settings,
                target_column="residual_target",
            )
            if not np.isfinite(residual_correction):
                residual_correction = 0.0
            current = {
                "naive": naive_predict(series, origin_month),
                "drift": drift_predict(series, origin_month, horizon),
                "ets": fit_predict_ets(series, origin_month, horizon, ets_params),
                "arima": arima_forecast,
                "lstm": fit_predict_lstm(
                    sequences,
                    sequence_targets,
                    sequence_origins,
                    sequence_target_months,
                    origin_month,
                    settings,
                ),
                "xgboost": max(fit_predict_xgb(direct_df, origin_month, xgb_params, settings), 0.0),
                "arima_xgboost": max(arima_forecast + residual_correction, 0.0),
            }
            actuals.append(actual)
            for model_name, prediction in current.items():
                forecasts[model_name].append(prediction)
                prediction_rows.append(
                    {
                        "Track": "thesis_replication",
                        "Brand": brand,
                        "Horizon": horizon,
                        "TargetMonth": target_month,
                        "OriginMonth": origin_month,
                        "Model": model_name,
                        "Actual": actual,
                        "Prediction": prediction,
                        "AbsoluteError": abs(actual - prediction),
                        "SquaredError": (actual - prediction) ** 2,
                    }
                )

        y_true = np.asarray(actuals)
        benchmark = np.asarray(forecasts["naive"])
        for model_name in model_names:
            prediction = np.asarray(forecasts[model_name])
            metrics_rows.append(
                {
                    "Track": "thesis_replication",
                    "Brand": brand,
                    "Horizon": horizon,
                    "Model": model_name,
                    "n_test_points": len(prediction),
                    "RMSE": rmse(y_true, prediction),
                    "MAE": float(mean_absolute_error(y_true, prediction)),
                }
            )
            if model_name != "naive":
                statistic, pvalue = diebold_mariano(
                    y_true,
                    prediction,
                    benchmark,
                    horizon=horizon,
                )
                dm_rows.append(
                    {
                        "Track": "thesis_replication",
                        "Brand": brand,
                        "Horizon": horizon,
                        "Model": model_name,
                        "Benchmark": "naive",
                        "n_test_points": len(prediction),
                        "DM_Statistic": statistic,
                        "PValue": pvalue,
                    }
                )

    return metrics_rows, prediction_rows, tuning_rows, dm_rows


def save_outputs(
    config: ExperimentConfig,
    panel_summary: pd.DataFrame,
    metrics_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    tuning_rows: list[dict[str, Any]],
    dm_rows: list[dict[str, Any]],
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(metrics_rows)
    predictions = pd.DataFrame(prediction_rows)
    tuning = pd.DataFrame(tuning_rows)
    dm_tests = pd.DataFrame(dm_rows)
    overall, friedman = summarise_results(metrics)

    panel_summary.to_csv(config.output_dir / "panel_summary.csv", index=False)
    metrics.to_csv(config.output_dir / "metrics.csv", index=False)
    predictions.to_csv(config.output_dir / "predictions.csv", index=False)
    tuning.to_csv(config.output_dir / "tuning_summary.csv", index=False)
    dm_tests.to_csv(config.output_dir / "dm_tests.csv", index=False)
    overall.to_csv(config.output_dir / "overall_summary.csv", index=False)
    friedman.to_csv(config.output_dir / "friedman_test.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the corrected thesis-model replication.")
    parser.add_argument("--config", required=True, help="Path to replication config JSON.")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from completed brands in an existing output directory.",
    )
    args = parser.parse_args()

    require_replication_dependencies()
    config, settings = load_replication_config(Path(args.config))
    panel = load_private_dataset(config)
    panel_summary = validate_panel(panel)

    all_metrics: list[dict[str, Any]] = []
    all_predictions: list[dict[str, Any]] = []
    all_tuning: list[dict[str, Any]] = []
    all_dm: list[dict[str, Any]] = []
    completed_brands: set[str] = set()
    if args.resume and (config.output_dir / "metrics.csv").exists():
        existing_metrics = pd.read_csv(config.output_dir / "metrics.csv")
        existing_predictions = pd.read_csv(config.output_dir / "predictions.csv")
        existing_tuning = pd.read_csv(config.output_dir / "tuning_summary.csv")
        existing_dm = pd.read_csv(config.output_dir / "dm_tests.csv")
        all_metrics = existing_metrics.to_dict("records")
        all_predictions = existing_predictions.to_dict("records")
        all_tuning = existing_tuning.to_dict("records")
        all_dm = existing_dm.to_dict("records")
        completed_brands = set(existing_metrics["Brand"].unique())

    for brand in sorted(panel["Brand"].unique()):
        if brand in completed_brands:
            print(f"Skipping completed brand {brand}.")
            continue
        print(f"Running thesis replication for {brand}...")
        metrics, predictions, tuning, dm = evaluate_brand(brand, panel, config, settings)
        all_metrics.extend(metrics)
        all_predictions.extend(predictions)
        all_tuning.extend(tuning)
        all_dm.extend(dm)
        save_outputs(
            config,
            panel_summary,
            all_metrics,
            all_predictions,
            all_tuning,
            all_dm,
        )
    overall = pd.read_csv(config.output_dir / "overall_summary.csv")
    print(overall.to_string(index=False))
    print(f"Results written to: {config.output_dir}")


if __name__ == "__main__":
    main()
