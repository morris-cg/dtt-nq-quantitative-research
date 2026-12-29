
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

HORIZONS = [5, 10, 15, 20]

METRICS = [
    "realised_volatility",
    "absolute_return",
    "directional_return",
    "directional_efficiency"
]

FEATURES = [
    "pre_realised_volatility",
    "pre_range",
    "pre_total_movement",
    "pre_absolute_net_return"
]

BOOTSTRAP_ITERATIONS = 10000
BLOCK_LENGTH = 5

rng = np.random.default_rng(42)

# ============================================================
# LOAD RESULTS
# ============================================================

print("Loading results...")

df = pd.read_csv(
    "data/volatility_conditioned_event_results.csv"
)

df["date"] = pd.to_datetime(df["date"])
df["year"] = df["date"].dt.year

print("Observations:", len(df))
print("Unique events:", df["second_time"].nunique())
print("Years:", sorted(df["year"].unique()))

# ============================================================
# TEMPORAL ROBUSTNESS
# ============================================================

print("\nTEMPORAL ROBUSTNESS RESULTS")
print("===========================")

temporal_results = []

for year in sorted(df["year"].unique()):

    year_df = df[df["year"] == year]

    for horizon in HORIZONS:

        subset = year_df[
            year_df["horizon"] == horizon
        ]

        for metric in METRICS:

            temporal_results.append({

                "year": year,
                "horizon": horizon,
                "metric": metric,

                "observations": len(subset),
                "dates": subset["date"].nunique(),

                "sequence_mean": subset[
                    f"sequence_{metric}"
                ].mean(),

                "control_mean": subset[
                    f"control_{metric}"
                ].mean(),

                "difference": subset[
                    f"difference_{metric}"
                ].mean()
            })

temporal = pd.DataFrame(temporal_results)

print(temporal.round(4).to_string(index=False))

temporal.to_csv(
    "data/temporal_robustness_results.csv",
    index=False
)

# ============================================================
# MATCHING BALANCE AUDIT
# ============================================================

print("\nMATCHING BALANCE AUDIT")
print("======================")

events = df.drop_duplicates(
    subset=["date", "second_time"]
).copy()

balance_results = []

for feature in FEATURES:

    event_col = f"event_{feature}"
    control_col = f"control_{feature}"

    event_values = events[event_col].dropna()
    control_values = events[control_col].dropna()

    event_mean = event_values.mean()
    control_mean = control_values.mean()

    event_sd = event_values.std()
    control_sd = control_values.std()

    pooled_sd = np.sqrt(
        (event_sd ** 2 + control_sd ** 2) / 2
    )

    smd = (
        (event_mean - control_mean) / pooled_sd
        if pooled_sd > 0
        else np.nan
    )

    balance_results.append({

        "feature": feature,
        "event_mean": event_mean,
        "control_mean": control_mean,
        "event_sd": event_sd,
        "control_sd": control_sd,
        "standardised_mean_difference": smd,
        "absolute_smd": abs(smd)
    })

balance = pd.DataFrame(balance_results)

print(balance.round(4).to_string(index=False))

balance.to_csv(
    "data/matching_balance_audit.csv",
    index=False
)

# ============================================================
# MOVING-BLOCK BOOTSTRAP
# ============================================================

def moving_block_bootstrap(values):

    values = np.asarray(values, dtype=float)
    n = len(values)

    observed = np.nanmean(values)

    if n < BLOCK_LENGTH:
        return np.nan, np.nan, np.nan

    centred = values - observed

    bootstrap_values = []
    null_values = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = []

        while len(indices) < n:

            start = rng.integers(
                0, n - BLOCK_LENGTH + 1
            )

            indices.extend(
                range(start, start + BLOCK_LENGTH)
            )

        indices = indices[:n]

        sample = values[indices]
        null_sample = centred[indices]

        bootstrap_values.append(np.nanmean(sample))
        null_values.append(np.nanmean(null_sample))

    lower, upper = np.percentile(
        bootstrap_values,
        [2.5, 97.5]
    )

    p_value = (
        1 + np.sum(
            np.abs(null_values) >= abs(observed)
        )
    ) / (len(null_values) + 1)

    return lower, upper, p_value

# ============================================================
# YEAR-SPECIFIC VOLATILITY BOOTSTRAP
# ============================================================

print("\nYEAR-SPECIFIC VOLATILITY BOOTSTRAP")
print("==================================")

bootstrap_results = []

for year in sorted(df["year"].unique()):

    year_df = df[df["year"] == year]

    for horizon in HORIZONS:

        subset = year_df[
            year_df["horizon"] == horizon
        ]

        daily = subset.groupby("date")[
            "difference_realised_volatility"
        ].mean().sort_index()

        values = daily.values

        lower, upper, p_value = moving_block_bootstrap(values)

        bootstrap_results.append({

            "year": year,
            "horizon": horizon,
            "dates": len(values),
            "mean_difference": np.mean(values),
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value
        })

bootstrap = pd.DataFrame(bootstrap_results)

print(bootstrap.round(4).to_string(index=False))

bootstrap.to_csv(
    "data/temporal_robustness_bootstrap.csv",
    index=False
)

# ============================================================
# FINISH
# ============================================================

print("\nFILES SAVED")
print("===========")

print("data/temporal_robustness_results.csv")
print("data/matching_balance_audit.csv")
print("data/temporal_robustness_bootstrap.csv")

print("\nAnalysis complete.")
