# DTT-Inspired NQ Futures Research

Empirical research into time-based liquidity-sweep concepts associated with *Digital Time Theory* (DTT), using one-minute Nasdaq-100 E-mini futures (NQ) data.

> **Research status:** exploratory empirical study. The results do not establish a profitable or executable trading strategy.

## Research questions

1. Do individual liquidity-sweep proxies during the New York morning show a reliable directional return effect?
2. Are opposing-sweep sequences associated with elevated subsequent realised volatility?
3. Does adding a sequence-completion indicator improve out-of-sample volatility forecasts?

## Main findings

| Research component | Finding | Interpretation |
|---|---|---|
| Individual liquidity sweeps | No robust directional return effect | Sweep direction did not reliably predict subsequent returns. |
| Opposing-sweep sequences | Higher subsequent realised volatility | Sequence events were associated with elevated volatility relative to matched historical controls. |
| Volatility forecasting | Negligible incremental RMSE improvement | Adding the sequence indicator did not materially improve out-of-sample forecasts. |
| Extreme-volatility regimes | Significant underprediction | The baseline model struggled to capture extreme market conditions, particularly on 7 April 2025. |

### Matched-control volatility results

The strict matched-control analysis produced the following differences in subsequent realised volatility between sequence events and historical controls:

| Forward horizon | Mean volatility difference (NQ points) | 95% confidence interval |
|---|---:|---:|
| 5 minutes | +2.91 | +0.93 to +5.09 |
| 10 minutes | +4.22 | +2.09 to +6.67 |
| 15 minutes | +4.87 | +2.35 to +7.73 |
| 20 minutes | +5.41 | +2.70 to +8.32 |

After multiple-testing adjustment across the 16 tested metrics and horizons, the 10-, 15- and 20-minute volatility results remained statistically significant. The 5-minute result did not.

### Interpretation

The strongest empirical finding was an association between opposing-sweep sequences and elevated subsequent realised volatility. However, the sequence indicator did not provide meaningful incremental forecasting improvement in the tested Ridge regression models.

These findings are conditional on the operational event definitions, matching procedure and historical dataset. They do not establish causality, directional predictability or a profitable trading strategy.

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
    A["1. Data Acquisition"] --> B["2. Data Cleaning"]
    B --> C["3. Market Data Construction"]
    C --> D["4. Feature Engineering"]
    D --> E["5. Sweep Identification"]
    E --> F["6. Individual Sweep Analysis"]
    F --> G["7. Historical Control Matching"]
    G --> H["8. Sequence & Volatility Analysis"]
    H --> I["9. Statistical Validation"]
    I --> J["10. Out-of-Sample Forecasting"]

    J --> K["Research Conclusions"]

    K --> L["No robust directional edge"]
    K --> M["Higher volatility after sweep sequences"]
    K --> N["No meaningful forecast improvement"]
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

## Analysis script guide

The Python scripts are organised conceptually by research stage. They currently remain in the repository root to preserve existing relative file paths.

| Research stage | Representative scripts | Purpose |
|---|---|---|
| Data inspection and cleaning | `inspect_data.py`, `audit_data.py`, `clean_data.py`, `prepare_research_data.py` | Inspect source data, identify quality issues and prepare the cleaned research dataset. |
| Data validation | `validate_clean_data.py`, `analyse_gaps.py`, `flag_anomalies.py` | Validate cleaned observations, investigate gaps and assess suspicious records. |
| Feature construction | `build_15min_data.py`, `build_judas_features.py`, `refine_judas_liquidity.py` | Construct derived market data and time-based research features. |
| Sweep identification and analysis | `test_individual_swing_sweeps.py`, `analyse_sweep_outcomes.py`, `analyse_sweep_sequence_structure.py` | Identify sweep events and investigate individual and opposing-sweep behaviour. |
| Control analysis | `analyse_matched_controls.py`, `audit_control_matching.py`, `analyse_volatility_conditioned_controls.py` | Construct and evaluate historical comparison observations. |
| Statistical validation | `analyse_final_statistical_validation.py`, `analyse_final_robustness.py`, `analyse_temporal_robustness.py` | Test statistical significance and evaluate robustness. |
| Forecasting and model evaluation | `analyse_sequence_forecasting.py`, `compare_target_transformations.py`, `inspect_original_model_errors.py` | Compare forecasting models and investigate prediction errors. |


The core pipeline above reproduces the principal data-preparation, event-identification, statistical-validation and forecasting stages. The remaining scripts represent supplementary analyses and exploratory work rather than steps in a single automated pipeline.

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

### 1. Environment setup

Python 3.10 or later is recommended.

Clone the repository and navigate to the project directory:

```powershell
git clone https://github.com/morris-cg/dtt-nq-quantitative-research.git
cd dtt-nq-quantitative-research
```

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

### 2. Market data requirements

The original vendor-supplied NQ one-minute market data is not included in this repository due to licensing considerations.

Obtain the original data independently and place it in the `data/` directory.

The complete preprocessing pipeline requires:

- `NQ_1min.csv` — original one-minute NQ market data.

The preprocessing scripts generate:

- `NQ_1min_clean.csv` — cleaned market data.
- `NQ_1min_review.csv` — data prepared for quality review.
- `NQ_1min_research.csv` — final research dataset.

These local data files are excluded from Git tracking.

Refer to [`data/README.md`](data/README.md) for further information.

### 3. Running the research

Run scripts from the repository root directory so relative paths resolve correctly.

#### Core research pipeline

Execute the following scripts in order.

**Stage 1 — Data preparation**

```powershell
python clean_data.py
python flag_anomalies.py
python prepare_research_data.py
```

**Stage 2 — Individual sweep identification**

```powershell
python test_individual_swing_sweeps.py
```

**Stage 3 — Sequence construction**

```powershell
python analyse_sweep_sequence_structure.py
```

**Stage 4 — Statistical validation**

```powershell
python analyse_final_statistical_validation.py
```

**Stage 5 — Volatility forecasting**

```powershell
python analyse_sequence_forecasting.py
```

#### Additional analyses

Other scripts provide supplementary robustness checks, exploratory analysis, diagnostics and alternative modelling approaches.

These scripts may depend on intermediate datasets generated by earlier analyses. Check their input requirements before running them.

### 4. Reproducibility considerations

The repository contains selected derived datasets and statistical results to support inspection of the reported findings.

Reproducing the complete analysis requires the original market data and execution of the relevant preprocessing and analysis scripts.

Results may also depend on the availability and version of the underlying market data.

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
