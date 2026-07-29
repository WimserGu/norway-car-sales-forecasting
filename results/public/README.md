# Public results

`sample_run/` contains the full output of the synthetic-data example.

Files prefixed with `2025_private_` contain aggregate evaluation metrics from the confidential-data experiment. They do not include monthly actual sales or individual predictions.

`2025_private_dm_tests.csv` contains model-versus-benchmark test statistics by brand and horizon, but no observed or predicted sales values.

`thesis_replication_sample/` contains the complete synthetic run for the seven thesis model families.

Files prefixed with `thesis_replication_private_2025_` contain only private-data aggregate metrics and forecast-comparison statistics. Private monthly actuals and predictions remain under ignored `results/private/`.
