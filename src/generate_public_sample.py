from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def generate_indicators() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    months = pd.date_range("2018-01-01", "2025-12-01", freq="MS")
    t = np.arange(len(months))
    annual = np.sin(2 * np.pi * months.month.to_numpy() / 12)

    return pd.DataFrame(
        {
            "Month": months,
            "market_size": np.maximum(
                np.round(12500 + 28 * t + 2200 * annual + rng.normal(0, 850, len(t))),
                2500,
            ).astype(int),
            "BEV_share": np.clip(25 + 0.78 * t + 4 * annual + rng.normal(0, 1.8, len(t)), 5, 98),
            "oil_price_USD_barrel": 72 + 9 * np.sin(2 * np.pi * t / 30) + rng.normal(0, 2.2, len(t)),
            "electricity_price_EUR_MWh": 48 + 15 * np.sin(2 * np.pi * t / 20) + rng.normal(0, 4, len(t)),
            "CPI_index_2015_100": 106 + 0.32 * t + 0.5 * annual,
            "ER_NorgesBank_USD_NOK_M": 8.1 + 0.025 * t + 0.35 * np.sin(2 * np.pi * t / 24),
            "Interest_rate_3M_interbank_pct": np.clip(
                1.0 + 0.025 * t + 0.7 * np.sin(2 * np.pi * t / 40),
                0,
                None,
            ),
            "UNRATE_OECD_pct_M": np.clip(4.2 - 0.006 * t + 0.45 * annual + rng.normal(0, 0.15, len(t)), 2, None),
        }
    )


def generate_sales(sample_indicators: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    brands = ["SampleBrand_A", "SampleBrand_B", "SampleBrand_C"]
    rows = []

    for idx, brand in enumerate(brands):
        base_level = [420, 730, 1180][idx]
        trend = [1.5, 0.8, 2.0][idx]
        season_strength = [90, 150, 220][idx]
        bev_weight = [1.8, 2.2, 2.8][idx]
        noise_scale = [35, 55, 90][idx]

        for t, row in enumerate(sample_indicators.itertuples(index=False)):
            month = row.Month
            season = season_strength * np.sin(2 * np.pi * month.month / 12)
            market_effect = 0.015 * row.market_size
            bev_effect = bev_weight * row.BEV_share
            rate_effect = -22 * row.Interest_rate_3M_interbank_pct
            electricity_effect = -0.8 * row.electricity_price_EUR_MWh
            noise = rng.normal(0, noise_scale)
            value = base_level + trend * t + season + market_effect + bev_effect + rate_effect + electricity_effect + noise
            rows.append({"Brand": brand, "Sales": max(int(round(value)), 1), "date": month})

    return pd.DataFrame(rows)


def main() -> None:
    base = Path(__file__).resolve().parent.parent
    public_dir = base / "data" / "public"
    public_dir.mkdir(parents=True, exist_ok=True)

    sample_indicators = generate_indicators()
    sample_sales = generate_sales(sample_indicators)
    sample_indicators.to_csv(public_dir / "sample_indicators.csv", index=False)
    sample_sales.to_csv(public_dir / "sample_sales.csv", index=False)

    print("Wrote sample_sales.csv")
    print("Wrote sample_indicators.csv")


if __name__ == "__main__":
    main()
