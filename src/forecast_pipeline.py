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
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX


warnings.filterwarnings("ignore")


MONTHLY_SEASONAL_PERIOD = 12


@dataclass(frozen=True)
class ExperimentConfig:
    sales_file: Path
    sales_sheet: str
    indicators_file: Path
    output_dir: Path
    train_end: str
    holdout_start: str
    holdout_end: str
    horizons: list[int]
    target_brands: list[str] | None
    exog_columns: list[str]
    y_lags: list[int]
    exog_lags: list[int]
    ridge_alphas: list[float]
    hgb_grid: list[dict[str, Any]]
    sarima_grid: list[dict[str, Any]]
    ets_grid: list[dict[str, Any]]
    n_jobs: int


def load_config(config_path: Path) -> ExperimentConfig:
    with config_path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    base_dir = config_path.resolve().parent.parent

    return ExperimentConfig(
        sales_file=(base_dir / raw["sales_file"]).resolve(),
        sales_sheet=raw.get("sales_sheet", "Sheet2"),
        indicators_file=(base_dir / raw["indicators_file"]).resolve(),
        output_dir=(base_dir / raw["output_dir"]).resolve(),
        train_end=raw["train_end"],
        holdout_start=raw["holdout_start"],
        holdout_end=raw["holdout_end"],
        horizons=list(raw["horizons"]),
        target_brands=raw.get("target_brands"),
        exog_columns=list(raw["exog_columns"]),
        y_lags=list(raw["y_lags"]),
        exog_lags=list(raw["exog_lags"]),
        ridge_alphas=list(raw["ridge_alphas"]),
        hgb_grid=list(raw["hgb_grid"]),
        sarima_grid=list(raw["sarima_grid"]),
        ets_grid=list(raw["ets_grid"]),
        n_jobs=int(raw.get("n_jobs", 1)),
    )


def load_private_dataset(config: ExperimentConfig) -> pd.DataFrame:
    if config.sales_file.suffix.lower() == ".csv":
        sales = pd.read_csv(config.sales_file)
    else:
        sales = pd.read_excel(config.sales_file, sheet_name=config.sales_sheet)
    if not {"Brand", "Sales", "date"}.issubset(sales.columns):
        raise ValueError("Sales sheet must contain Brand, Sales, and date columns.")

    if config.indicators_file.suffix.lower() == ".csv":
        indicators = pd.read_csv(config.indicators_file)
    else:
        indicators = pd.read_excel(config.indicators_file)
    if "Month" not in indicators.columns:
        raise ValueError("Indicators file must contain a Month column.")

    sales = sales.rename(columns={"date": "Month"}).copy()
    sales["Month"] = pd.to_datetime(sales["Month"]).dt.to_period("M").dt.to_timestamp()
    indicators["Month"] = pd.to_datetime(indicators["Month"]).dt.to_period("M").dt.to_timestamp()

    merged = sales.merge(indicators, on="Month", how="inner")
    merged = merged.sort_values(["Brand", "Month"]).reset_index(drop=True)

    holdout_end = pd.Timestamp(config.holdout_end)
    merged = merged.loc[merged["Month"] <= holdout_end].copy()

    if config.target_brands:
        merged = merged.loc[merged["Brand"].isin(config.target_brands)].copy()

    return merged


def validate_panel(panel: pd.DataFrame) -> pd.DataFrame:
    counts = panel.groupby("Brand")["Month"].nunique().rename("n_months")
    summary = counts.to_frame()
    summary["min_month"] = panel.groupby("Brand")["Month"].min()
    summary["max_month"] = panel.groupby("Brand")["Month"].max()
    return summary.reset_index()


def add_lag_features(df: pd.DataFrame, y_lags: list[int], exog_cols: list[str], exog_lags: list[int]) -> pd.DataFrame:
    df = df.sort_values("Month").copy()

    for lag in y_lags:
        df[f"sales_lag_{lag}"] = df["Sales"].shift(lag)

    for col in exog_cols:
        for lag in exog_lags:
            df[f"{col}_lag_{lag}"] = df[col].shift(lag)

    month_num = df["Month"].dt.month
    df["month_sin"] = np.sin(2 * np.pi * month_num / 12)
    df["month_cos"] = np.cos(2 * np.pi * month_num / 12)
    df["time_index"] = np.arange(len(df))
    return df


def build_direct_dataset(brand_df: pd.DataFrame, config: ExperimentConfig, horizon: int) -> pd.DataFrame:
    df = add_lag_features(brand_df, config.y_lags, config.exog_columns, config.exog_lags)
    df["target"] = df["Sales"].shift(-horizon)
    df["target_month"] = df["Month"].shift(-horizon)
    feature_cols = [
        "month_sin",
        "month_cos",
        "time_index",
        *[f"sales_lag_{lag}" for lag in config.y_lags],
        *[f"{col}_lag_{lag}" for col in config.exog_columns for lag in config.exog_lags],
    ]
    direct = df[["Month", "target_month", "target", "Sales", *feature_cols]].copy()
    direct = direct.dropna(subset=["target_month"]).reset_index(drop=True)
    return direct


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return math.sqrt(mean_squared_error(y_true, y_pred))


def tune_ridge(direct_df: pd.DataFrame, config: ExperimentConfig) -> dict[str, Any]:
    dev = direct_df.loc[direct_df["target_month"] <= pd.Timestamp(config.train_end)].copy()
    feature_cols = [c for c in dev.columns if c not in {"Month", "target_month", "target", "Sales"}]
    X = dev[feature_cols]
    y = np.log1p(dev["target"].to_numpy())

    splitter = TimeSeriesSplit(n_splits=min(5, max(2, len(dev) // 12)))
    best_alpha = None
    best_score = float("inf")

    for alpha in config.ridge_alphas:
        scores = []
        for train_idx, valid_idx in splitter.split(X):
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("ridge", Ridge(alpha=alpha)),
                ]
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            pred = np.expm1(model.predict(X.iloc[valid_idx]))
            scores.append(rmse(dev["target"].iloc[valid_idx].to_numpy(), pred))
        score = float(np.mean(scores))
        if score < best_score:
            best_score = score
            best_alpha = alpha

    return {"alpha": best_alpha, "cv_rmse": best_score}


def fit_predict_ridge(
    direct_df: pd.DataFrame,
    origin_month: pd.Timestamp,
    params: dict[str, Any],
) -> float:
    feature_cols = [c for c in direct_df.columns if c not in {"Month", "target_month", "target", "Sales"}]
    train = direct_df.loc[direct_df["target_month"] <= origin_month].copy()
    test = direct_df.loc[direct_df["Month"] == origin_month, feature_cols]
    if train.empty or test.empty:
        return np.nan

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=params["alpha"])),
        ]
    )
    model.fit(train[feature_cols], np.log1p(train["target"].to_numpy()))
    pred = np.expm1(model.predict(test))[0]
    return float(max(pred, 0.0))


def tune_hgb(direct_df: pd.DataFrame, config: ExperimentConfig) -> dict[str, Any]:
    dev = direct_df.loc[direct_df["target_month"] <= pd.Timestamp(config.train_end)].copy()
    feature_cols = [c for c in dev.columns if c not in {"Month", "target_month", "target", "Sales"}]
    X = dev[feature_cols]
    y = np.log1p(dev["target"].to_numpy())

    splitter = TimeSeriesSplit(n_splits=min(5, max(2, len(dev) // 12)))
    best_params = None
    best_score = float("inf")

    for params in config.hgb_grid:
        scores = []
        for train_idx, valid_idx in splitter.split(X):
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    (
                        "hgb",
                        HistGradientBoostingRegressor(
                            learning_rate=params["learning_rate"],
                            max_depth=params["max_depth"],
                            max_leaf_nodes=params["max_leaf_nodes"],
                            min_samples_leaf=params["min_samples_leaf"],
                            l2_regularization=params["l2_regularization"],
                            random_state=42,
                        ),
                    ),
                ]
            )
            model.fit(X.iloc[train_idx], y[train_idx])
            pred = np.expm1(model.predict(X.iloc[valid_idx]))
            scores.append(rmse(dev["target"].iloc[valid_idx].to_numpy(), pred))
        score = float(np.mean(scores))
        if score < best_score:
            best_score = score
            best_params = params

    if best_params is None:
        raise ValueError("HGB tuning failed to find valid parameters.")

    return {**best_params, "cv_rmse": best_score}


def fit_predict_hgb(
    direct_df: pd.DataFrame,
    origin_month: pd.Timestamp,
    params: dict[str, Any],
) -> float:
    feature_cols = [c for c in direct_df.columns if c not in {"Month", "target_month", "target", "Sales"}]
    train = direct_df.loc[direct_df["target_month"] <= origin_month].copy()
    test = direct_df.loc[direct_df["Month"] == origin_month, feature_cols]
    if train.empty or test.empty:
        return np.nan

    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "hgb",
                HistGradientBoostingRegressor(
                    learning_rate=params["learning_rate"],
                    max_depth=params["max_depth"],
                    max_leaf_nodes=params["max_leaf_nodes"],
                    min_samples_leaf=params["min_samples_leaf"],
                    l2_regularization=params["l2_regularization"],
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(train[feature_cols], np.log1p(train["target"].to_numpy()))
    pred = np.expm1(model.predict(test))[0]
    return float(max(pred, 0.0))


def fit_ets_config(series: pd.Series, config: ExperimentConfig) -> dict[str, Any]:
    best_cfg = None
    best_aic = float("inf")
    y = np.log1p(series.to_numpy())

    for candidate in config.ets_grid:
        try:
            model = ExponentialSmoothing(
                y,
                trend=candidate["trend"],
                seasonal=candidate["seasonal"],
                seasonal_periods=MONTHLY_SEASONAL_PERIOD if candidate["seasonal"] else None,
                damped_trend=candidate["damped_trend"],
                initialization_method="estimated",
            )
            fitted = model.fit(optimized=True, use_brute=False)
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best_cfg = candidate
        except Exception:
            continue

    if best_cfg is None:
        raise ValueError("ETS configuration search failed.")
    return {**best_cfg, "aic": best_aic}


def fit_predict_ets(series: pd.Series, origin_month: pd.Timestamp, horizon: int, params: dict[str, Any]) -> float:
    train = series.loc[series.index <= origin_month]
    y = np.log1p(train.to_numpy())
    model = ExponentialSmoothing(
        y,
        trend=params["trend"],
        seasonal=params["seasonal"],
        seasonal_periods=MONTHLY_SEASONAL_PERIOD if params["seasonal"] else None,
        damped_trend=params["damped_trend"],
        initialization_method="estimated",
    )
    fitted = model.fit(optimized=True, use_brute=False)
    pred = np.expm1(fitted.forecast(horizon)[-1])
    return float(max(pred, 0.0))


def fit_sarima_config(series: pd.Series, config: ExperimentConfig) -> dict[str, Any]:
    best_cfg = None
    best_aic = float("inf")
    y = np.log1p(series.to_numpy())

    for candidate in config.sarima_grid:
        try:
            model = SARIMAX(
                y,
                order=tuple(candidate["order"]),
                seasonal_order=tuple(candidate["seasonal_order"]),
                trend=candidate["trend"],
                enforce_stationarity=False,
                enforce_invertibility=False,
            )
            fitted = model.fit(disp=False)
            if np.isfinite(fitted.aic) and fitted.aic < best_aic:
                best_aic = float(fitted.aic)
                best_cfg = candidate
        except Exception:
            continue

    if best_cfg is None:
        raise ValueError("SARIMA configuration search failed.")
    return {**best_cfg, "aic": best_aic}


def fit_predict_sarima(series: pd.Series, origin_month: pd.Timestamp, horizon: int, params: dict[str, Any]) -> float:
    train = series.loc[series.index <= origin_month]
    y = np.log1p(train.to_numpy())
    model = SARIMAX(
        y,
        order=tuple(params["order"]),
        seasonal_order=tuple(params["seasonal_order"]),
        trend=params["trend"],
        enforce_stationarity=False,
        enforce_invertibility=False,
    )
    fitted = model.fit(disp=False)
    pred = np.expm1(fitted.forecast(horizon)[-1])
    return float(max(pred, 0.0))


def seasonal_naive_predict(series: pd.Series, target_month: pd.Timestamp) -> float:
    lag_month = target_month - pd.DateOffset(months=12)
    if lag_month in series.index:
        return float(series.loc[lag_month])
    return float(series.iloc[-1])


def diebold_mariano(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    horizon: int,
    power: int = 2,
) -> tuple[float, float]:
    """Return a Harvey-corrected DM statistic and two-sided p-value."""
    e1 = np.abs(y_true - pred_a) ** power
    e2 = np.abs(y_true - pred_b) ** power
    d = e1 - e2
    if len(d) < 3 or np.allclose(d.var(ddof=1), 0.0):
        return 0.0, 1.0

    n_obs = len(d)
    centered = d - d.mean()
    max_lag = min(horizon - 1, n_obs - 1)
    long_run_variance = float(np.dot(centered, centered) / n_obs)
    for lag in range(1, max_lag + 1):
        autocovariance = float(np.dot(centered[lag:], centered[:-lag]) / n_obs)
        bartlett_weight = 1 - lag / (max_lag + 1)
        long_run_variance += 2 * bartlett_weight * autocovariance

    variance_of_mean = long_run_variance / n_obs
    if variance_of_mean <= 0 or not np.isfinite(variance_of_mean):
        return float("nan"), float("nan")

    stat = float(d.mean() / np.sqrt(variance_of_mean))
    correction_term = (n_obs + 1 - 2 * horizon + horizon * (horizon - 1) / n_obs) / n_obs
    if correction_term > 0:
        stat *= math.sqrt(correction_term)
    pvalue = 2 * (1 - stats.t.cdf(np.abs(stat), df=len(d) - 1))
    return float(stat), float(pvalue)


def evaluate_brand(
    brand: str,
    panel: pd.DataFrame,
    config: ExperimentConfig,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    brand_df = panel.loc[panel["Brand"] == brand].copy().sort_values("Month")
    series = brand_df.set_index("Month")["Sales"].asfreq("MS")
    train_end = pd.Timestamp(config.train_end)
    holdout_start = pd.Timestamp(config.holdout_start)
    holdout_end = pd.Timestamp(config.holdout_end)

    dev_series = series.loc[series.index <= train_end]
    ets_params = fit_ets_config(dev_series, config)
    sarima_params = fit_sarima_config(dev_series, config)

    metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    dm_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = [
        {"Brand": brand, "Model": "ets", **ets_params},
        {"Brand": brand, "Model": "sarima", **sarima_params},
    ]

    for horizon in config.horizons:
        direct_df = build_direct_dataset(brand_df, config, horizon)
        ridge_params = tune_ridge(direct_df, config)
        hgb_params = tune_hgb(direct_df, config)
        tuning_rows.extend(
            [
                {"Brand": brand, "Model": "ridge", "Horizon": horizon, **ridge_params},
                {"Brand": brand, "Model": "hgb", "Horizon": horizon, **hgb_params},
            ]
        )

        target_months = pd.date_range(holdout_start, holdout_end, freq="MS")
        horizon_preds: dict[str, list[float]] = {"seasonal_naive": [], "ets": [], "sarima": [], "ridge": [], "hgb": []}
        horizon_actuals: list[float] = []

        for target_month in target_months:
            origin_month = target_month - pd.DateOffset(months=horizon)
            if origin_month not in series.index:
                continue
            actual = float(series.loc[target_month])
            preds = {
                "seasonal_naive": seasonal_naive_predict(series.loc[series.index <= origin_month], target_month),
                "ets": fit_predict_ets(series, origin_month, horizon, ets_params),
                "sarima": fit_predict_sarima(series, origin_month, horizon, sarima_params),
                "ridge": fit_predict_ridge(direct_df, origin_month, ridge_params),
                "hgb": fit_predict_hgb(direct_df, origin_month, hgb_params),
            }
            horizon_actuals.append(actual)

            for model_name, pred in preds.items():
                horizon_preds[model_name].append(pred)
                prediction_rows.append(
                    {
                        "Brand": brand,
                        "Horizon": horizon,
                        "TargetMonth": target_month,
                        "OriginMonth": origin_month,
                        "Model": model_name,
                        "Actual": actual,
                        "Prediction": pred,
                        "AbsoluteError": abs(actual - pred),
                        "SquaredError": (actual - pred) ** 2,
                    }
                )

        y_true = np.array(horizon_actuals)
        for model_name, preds in horizon_preds.items():
            pred_arr = np.array(preds)
            metrics_rows.append(
                {
                    "Brand": brand,
                    "Horizon": horizon,
                    "Model": model_name,
                    "n_test_points": len(pred_arr),
                    "RMSE": rmse(y_true, pred_arr),
                    "MAE": float(mean_absolute_error(y_true, pred_arr)),
                }
            )

        baseline_preds = np.array(horizon_preds["seasonal_naive"])
        for model_name in ("ets", "sarima", "ridge", "hgb"):
            dm_stat, dm_pvalue = diebold_mariano(
                y_true,
                np.array(horizon_preds[model_name]),
                baseline_preds,
                horizon=horizon,
            )
            dm_rows.append(
                {
                    "Brand": brand,
                    "Horizon": horizon,
                    "Model": model_name,
                    "Benchmark": "seasonal_naive",
                    "n_test_points": len(y_true),
                    "DM_Statistic": dm_stat,
                    "PValue": dm_pvalue,
                }
            )

    return metrics_rows, prediction_rows, tuning_rows, dm_rows


def summarise_results(metrics_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    score_rows = metrics_df.loc[~metrics_df["Model"].str.endswith("_dm")].copy()
    rank_df = score_rows.copy()
    rank_df["RMSE_Rank"] = rank_df.groupby(["Brand", "Horizon"])["RMSE"].rank(method="dense")
    overall = (
        rank_df.groupby("Model")
        .agg(
            Mean_RMSE=("RMSE", "mean"),
            Mean_MAE=("MAE", "mean"),
            Mean_RMSE_Rank=("RMSE_Rank", "mean"),
        )
        .sort_values(["Mean_RMSE_Rank", "Mean_RMSE"])
        .reset_index()
    )

    pivot = rank_df.pivot_table(index=["Brand", "Horizon"], columns="Model", values="RMSE")
    friedman = None
    if pivot.shape[1] >= 3:
        stat, pvalue = stats.friedmanchisquare(*[pivot[col].to_numpy() for col in pivot.columns])
        friedman = pd.DataFrame([{"Statistic": stat, "PValue": pvalue, "Cells": int(pivot.shape[0])}])
    else:
        friedman = pd.DataFrame([{"Statistic": np.nan, "PValue": np.nan, "Cells": int(pivot.shape[0])}])

    return overall, friedman


def save_outputs(
    config: ExperimentConfig,
    panel_summary: pd.DataFrame,
    metrics_rows: list[dict[str, Any]],
    prediction_rows: list[dict[str, Any]],
    tuning_rows: list[dict[str, Any]],
    dm_rows: list[dict[str, Any]],
) -> None:
    config.output_dir.mkdir(parents=True, exist_ok=True)

    panel_summary.to_csv(config.output_dir / "panel_summary.csv", index=False)

    metrics_df = pd.DataFrame(metrics_rows)
    prediction_df = pd.DataFrame(prediction_rows)
    tuning_df = pd.DataFrame(tuning_rows)
    dm_df = pd.DataFrame(dm_rows)
    overall_df, friedman_df = summarise_results(metrics_df)

    metrics_df.to_csv(config.output_dir / "metrics.csv", index=False)
    prediction_df.to_csv(config.output_dir / "predictions.csv", index=False)
    tuning_df.to_csv(config.output_dir / "tuning_summary.csv", index=False)
    dm_df.to_csv(config.output_dir / "dm_tests.csv", index=False)
    overall_df.to_csv(config.output_dir / "overall_summary.csv", index=False)
    friedman_df.to_csv(config.output_dir / "friedman_test.csv", index=False)

    public_summary = metrics_df.loc[~metrics_df["Model"].str.endswith("_dm")].copy()
    public_summary.to_csv(config.output_dir / "public_metrics.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leakage-safe automobile sales forecasting experiments.")
    parser.add_argument("--config", required=True, help="Path to experiment config JSON.")
    args = parser.parse_args()

    config = load_config(Path(args.config))
    panel = load_private_dataset(config)
    panel_summary = validate_panel(panel)

    brands = sorted(panel["Brand"].unique())
    results = Parallel(n_jobs=config.n_jobs)(
        delayed(evaluate_brand)(brand, panel, config)
        for brand in brands
    )

    metrics_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    tuning_rows: list[dict[str, Any]] = []
    dm_rows: list[dict[str, Any]] = []
    for metric_chunk, prediction_chunk, tuning_chunk, dm_chunk in results:
        metrics_rows.extend(metric_chunk)
        prediction_rows.extend(prediction_chunk)
        tuning_rows.extend(tuning_chunk)
        dm_rows.extend(dm_chunk)

    save_outputs(config, panel_summary, metrics_rows, prediction_rows, tuning_rows, dm_rows)

    summary = pd.DataFrame(metrics_rows)
    headline = (
        summary.loc[~summary["Model"].str.endswith("_dm")]
        .groupby("Model")["RMSE"]
        .mean()
        .sort_values()
        .reset_index()
    )
    print(headline.to_string(index=False))
    print(f"Results written to: {config.output_dir}")


if __name__ == "__main__":
    main()
