# Data Directory

Do not commit raw vendor-supplied market data unless its licence explicitly permits redistribution.

## Source data

The core research pipeline begins with:

- `NQ_1min.csv` — original one-minute NQ futures data obtained from the data provider.

## Generated datasets

The preprocessing pipeline generates:

- `NQ_1min_clean.csv` — cleaned one-minute dataset.
- `NQ_1min_review.csv` — dataset containing records flagged for review.
- `NQ_1min_research.csv` — final one-minute research dataset.

Additional analysis scripts may generate:

- `NQ_15min_research.csv` — resampled 15-minute research dataset.

These local datasets are excluded from Git tracking by `.gitignore`.

## Research outputs

Derived research outputs may be committed selectively where appropriate, including:

- Statistical validation summaries and bootstrap results.
- Sequence forecasting comparison summaries.
- Model error analysis outputs.

Before publishing any CSV, check that it does not contain raw market bars, licensed vendor data, personal information, or unnecessary high-volume intermediate records.