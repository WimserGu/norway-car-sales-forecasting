from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast_pipeline import (
    add_lag_features,
    diebold_mariano,
    load_config,
    load_private_dataset,
)
from src.generate_public_sample import generate_indicators, generate_sales
from src.thesis_replication import drift_predict, feature_columns, naive_predict


ROOT = Path(__file__).resolve().parent.parent


class PublicDataTests(unittest.TestCase):
    def test_public_config_loads_only_through_holdout_end(self) -> None:
        config = load_config(ROOT / "config" / "public_sample_experiment.json")
        panel = load_private_dataset(config)

        self.assertEqual(panel["Brand"].nunique(), 3)
        self.assertEqual(panel["Month"].max(), pd.Timestamp("2025-12-01"))
        self.assertFalse(panel[["Brand", "Sales", "Month"]].isna().any().any())

    def test_generated_indicators_are_deterministic_and_monthly(self) -> None:
        first = generate_indicators()
        second = generate_indicators()

        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), 96)
        self.assertEqual(first["Month"].min(), pd.Timestamp("2018-01-01"))
        self.assertEqual(first["Month"].max(), pd.Timestamp("2025-12-01"))

    def test_committed_sample_matches_generator(self) -> None:
        expected_indicators = generate_indicators()
        expected_sales = generate_sales(expected_indicators)
        committed_indicators = pd.read_csv(
            ROOT / "data" / "public" / "sample_indicators.csv",
            parse_dates=["Month"],
        )
        committed_sales = pd.read_csv(
            ROOT / "data" / "public" / "sample_sales.csv",
            parse_dates=["date"],
        )

        pd.testing.assert_frame_equal(committed_indicators, expected_indicators)
        pd.testing.assert_frame_equal(committed_sales, expected_sales)

    def test_features_use_declared_lags(self) -> None:
        frame = pd.DataFrame(
            {
                "Month": pd.date_range("2020-01-01", periods=5, freq="MS"),
                "Sales": [10, 20, 30, 40, 50],
                "macro": [1, 2, 3, 4, 5],
            }
        )
        featured = add_lag_features(frame, y_lags=[1], exog_cols=["macro"], exog_lags=[1])

        self.assertEqual(featured.loc[2, "sales_lag_1"], 20)
        self.assertEqual(featured.loc[2, "macro_lag_1"], 2)
        self.assertNotIn("macro", [column for column in featured if column.endswith("_lag_0")])

    def test_dm_test_returns_valid_probability(self) -> None:
        actual = np.array([10, 12, 9, 13, 11, 15], dtype=float)
        model = np.array([10, 11, 10, 13, 12, 14], dtype=float)
        benchmark = np.array([8, 15, 6, 16, 8, 18], dtype=float)

        statistic, pvalue = diebold_mariano(actual, model, benchmark, horizon=1)

        self.assertTrue(np.isfinite(statistic))
        self.assertGreaterEqual(pvalue, 0)
        self.assertLessEqual(pvalue, 1)

    def test_thesis_benchmarks_match_definitions(self) -> None:
        index = pd.date_range("2020-01-01", periods=4, freq="MS")
        series = pd.Series([10.0, 15.0, 20.0, 25.0], index=index)

        self.assertEqual(naive_predict(series, index[-1]), 25.0)
        self.assertEqual(drift_predict(series, index[-1], horizon=3), 40.0)

    def test_hybrid_target_columns_are_never_regressors(self) -> None:
        direct = pd.DataFrame(
            columns=[
                "Month",
                "target_month",
                "target",
                "Sales",
                "sales_lag_1",
                "arima_base_forecast",
                "residual_target",
            ]
        )

        self.assertEqual(feature_columns(direct), ["sales_lag_1"])


if __name__ == "__main__":
    unittest.main()
