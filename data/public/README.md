# Public sample data

Both CSV files in this directory are deterministic synthetic data.

- `sample_sales.csv` matches the private sales schema but contains no original sales observations.
- `sample_indicators.csv` contains synthetic monthly predictors with plausible trends and seasonality.

Regenerate both files with:

```bash
python src/generate_public_sample.py
```

These files are intended for code execution and testing, not substantive economic interpretation.
