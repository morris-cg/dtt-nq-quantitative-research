# DTT-Inspired NQ Futures Research

Empirical research into time-based liquidity-sweep concepts associated with *Digital Time Theory* (DTT), using one-minute Nasdaq-100 E-mini futures (NQ) data.

> **Research status:** exploratory empirical study. The results do not establish a profitable or executable trading strategy.

## Research questions

1. Do individual liquidity-sweep proxies during the New York morning show a reliable directional return effect?
2. Are opposing-sweep sequences associated with elevated subsequent realised volatility?
3. Does adding a sequence-completion indicator improve out-of-sample volatility forecasts?

## Main findings

- **Individual sweeps:** no robust directional return edge was established. Mean returns were noisy, win rates were near 50%, and paired date-level bootstrap confidence intervals included zero.
- **Opposing-sweep sequences:** in the strict matched-control analysis, sequence events were associated with higher subsequent realised volatility than historical same-clock controls. The estimated differences were approximately +2.91, +4.22, +4.87 and +5.41 NQ points over 5-, 10-, 15- and 20-minute horizons.
- **Forecasting:** adding a binary sequence indicator to the baseline Ridge model produced negligible and inconsistent changes in out-of-sample RMSE.
- **Extreme regimes:** the simple forecasting model materially underpredicted high-volatility observations, particularly on 7 April 2025.

These are conditional associations under the operational definitions and data used in this project. They should not be interpreted as evidence of a trading edge.

## Data

The research used vendor-supplied one-minute NQ OHLCV data spanning 27 December 2023 to 29 December 2026.

The original dataset contained 1,059,408 observations. Following duplicate resolution and quality exclusions, the primary research dataset contained 1,059,368 observations, divided into 1,021 continuous one-minute segments.

The raw vendor data is **not included** in this repository. Obtain the data independently and check the provider's current terms before use or redistribution.

Source: [Trading-Commodity NQ historical data](https://trading-commodity.com/download/nq/)

## Method overview

- Inspect and audit source data before cleaning.
- Resolve duplicate timestamps and flag suspicious price records.
- Preserve gaps; do not synthetically fill missing one-minute bars.
- Require forward windows to contain exact expected timestamps and remain within the same continuous segment and futures session.
- Define pre-window swing points using a two-bar left/right local-extremum rule.
- Define bearish/bullish sweep proxies as a trade through a previously identified swing level followed by a close back through that level.
- Evaluate individual sweeps using 5-, 10-, 15- and 20-minute forward outcomes.
- Compare opposing-sweep sequence events with strictly prior same-clock historical controls, using pre-event volatility/range/movement features for matching.
- Use calendar-aware moving-block bootstrap inference for the final matched-control analysis.
- Evaluate forecasting models chronologically: 2025 test data trained on 2023–2024; 2026 test data trained on 2023–2025.

The event definitions are **researcher-coded proxies**, not a claim to have fully reproduced every discretionary condition in DTT.

## Research workflow

The project was developed through ten stages, progressing from raw market-data validation to statistical analysis and out-of-sample forecasting.

```mermaid
flowchart TD
    A["1. Data acquisition"] --> B["2. Data cleaning and validation"]
    B --> C["3. Market data construction"]
    C --> D["4. Feature construction"]
    D --> E["5. Liquidity-sweep identification"]
    E --> F["6. Individual sweep analysis"]
    F --> G["7. Historical control construction"]
    G --> H["8. Sequence and volatility analysis"]
    H --> I["9. Statistical validation and robustness"]
    I --> J["10. Out-of-sample forecasting"]

    J --> K["Final research conclusions"]

    K --> L["No robust directional edge established"]
    K --> M["Elevated volatility associated with opposing-sweep sequences"]
    K --> N["No meaningful incremental forecasting improvement"]
```

### Stage 1 — Data acquisition
Obtained historical one-minute NQ futures OHLCV data and inspected its structure, timestamp conventions, coverage and completeness.

### Stage 2 — Data cleaning and validation
Audited duplicate timestamps, suspicious price records and missing observations. Resolved duplicate records and excluded identified anomalies from the primary research dataset.

### Stage 3 — Market data construction
Constructed continuous research segments and derived 15-minute market data. Preserved unexplained gaps rather than artificially filling missing observations.

### Stage 4 — Feature construction
Developed time-based market features, including local swing levels, price ranges and realised-movement measures.

### Stage 5 — Liquidity-sweep identification
Implemented operational bearish and bullish sweep proxies using previously identified swing levels and subsequent candle closes.

### Stage 6 — Individual sweep analysis
Evaluated forward returns following individual sweep events across multiple horizons, testing whether either direction demonstrated a consistent directional effect.

### Stage 7 — Historical control construction
Developed historical same-clock control observations from strictly earlier trading dates. Matched controls using pre-event volatility, range and movement characteristics.

### Stage 8 — Sequence and volatility analysis
Identified opposing-sweep sequences and compared their subsequent realised volatility against matched historical controls.

### Stage 9 — Statistical validation and robustness
Applied date-aware bootstrap inference, multiple-testing adjustments and additional matching and temporal robustness checks.

### Stage 10 — Out-of-sample forecasting
Compared baseline and sequence-enhanced Ridge regression models using chronological train/test splits. Evaluated forecast errors, calibration and performance during extreme-volatility regimes.

### Research outcome

The analysis found an association between opposing-sweep sequences and elevated subsequent realised volatility, but did not establish robust directional predictability or meaningful incremental forecasting improvement from the sequence indicator.


## Repository layout

The analysis scripts currently use paths relative to the project root. Keep the `data/` directory at the root unless you also update the scripts.

```text
.
├── data/
│   ├── README.md
│   └── [derived research outputs only]
├── reports/
│   ├── DTT_NQ_Quantitative_Research_Report.pdf
│   └── DTT_NQ_Quantitative_Research_Report.docx
├── *.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Place the required source data in `data/` locally. The exact filenames and execution order are documented in the research report and the relevant scripts. Run scripts from the repository root so relative paths resolve correctly.

Example:

```powershell
python inspect_data.py
```

Do not run every script blindly: some scripts depend on intermediate CSV outputs generated by earlier scripts.

## Reproducibility and limitations

- The source vendor's exact treatment of omitted no-trade minutes and continuous-contract roll adjustments was not independently verified.
- The swing/sweep rules are simplified proxies for discretionary concepts.
- Matched controls improve observed pre-event balance but cannot eliminate unobserved confounding.
- Event windows may overlap; control reuse and matching-pool uncertainty are not fully eliminated by the bootstrap design.
- The forecasting model is a simple baseline, not a comprehensive model search.
- No bid–ask spread, commissions, slippage, queue position, market impact or execution simulation is included.
- Results are not evidence of profitability and are not investment advice.

## Report

See [`reports/DTT_NQ_Quantitative_Research_Report.pdf`](reports/DTT_NQ_Quantitative_Research_Report.pdf) for the full methodology, results, limitations and appendices.

## Author's note

This project was developed as an independent quantitative research exercise to practise data engineering, event-study design, matched-control analysis, statistical inference and out-of-sample model evaluation.
