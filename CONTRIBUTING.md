# Contributing

Thanks for helping improve this forecasting project.

## Development setup

```bash
python -m venv .venv
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## Pull requests

- Keep private or licensed sales data out of commits.
- Add or update tests when changing data preparation, feature construction, or evaluation.
- Preserve temporal ordering in every validation procedure.
- Document changes that affect the experiment protocol or reported metrics.

## Reproducibility

Use the synthetic public sample for tests and examples. Private-data results may be shared only as aggregate metrics that cannot reconstruct individual monthly observations.
