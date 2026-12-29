# Data directory

Do not commit raw vendor-supplied market data unless its licence explicitly permits redistribution.

## Expected local source files

The research scripts use one-minute NQ data and generate intermediate/derived CSV files in this directory. The principal cleaned research input is:

- `NQ_1min_research.csv` — local-only input; ignored by Git by default.
- `NQ_15min_research.csv` — local-only resampled input; ignored by Git by default.

Derived research outputs can be committed selectively where appropriate, for example:
- final statistical validation summaries and bootstrap outputs;
- sequence forecasting comparison summaries;
- original-model error summaries.

Before publishing any CSV, check that it does not contain raw market bars, licensed vendor data, personal information, or unnecessary high-volume intermediate records.
