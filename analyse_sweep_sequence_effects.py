
import pandas as pd
import numpy as np

# ==================================================
# SETTINGS
# ==================================================

HORIZONS = [5, 10, 15, 20]
BLOCK_LENGTH = 5
BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# ==================================================
# LOAD PREVIOUS RESULTS
# ==================================================

print("Loading previous robustness results...")

data = pd.read_csv(
    "data/final_robustness_event_results.csv"
)

events = pd.read_csv(
    "data/individual_swing_sweeps.csv"
)

events["date"] = events["date"].astype(str)
data["event_date"] = data["event_date"].astype(str)

data["overlapping_event"] = (
    data["overlapping_event"].astype(bool)
)

# Available trading dates in chronological order.
available_dates = sorted(
    events["date"].unique()
)

print(f"Trading dates: {len(available_dates)}")
print(f"Matched event observations: {len(data)}")

# ==================================================
# DEFINE EVENT POPULATIONS
# ==================================================

data["population"] = np.where(
    data["overlapping_event"],
    "sequence",
    "isolated"
)

# ==================================================
# EVENT COUNTS
# ==================================================

print("\nEVENT POPULATION COUNTS")
print("------------------------")

unique_events = data.drop_duplicates(
    subset=[
        "event_date",
        "event_time",
        "direction"
    ]
)

event_counts = unique_events.groupby(
    ["direction", "population"]
).size().unstack(fill_value=0)

print(event_counts)

# ==================================================
# DAILY AGGREGATION
# ==================================================

# First average multiple events in the same population
# on the same trading date.

daily = data.groupby(
    [
        "event_date",
        "direction",
        "horizon",
        "population"
    ]
)["difference"].mean().reset_index()

# ==================================================
# BUILD DAILY PANELS
# ==================================================

def make_panel(direction, horizon, population):

    subset = daily[
        (daily["direction"] == direction) &
        (daily["horizon"] == horizon) &
        (daily["population"] == population)
    ]

    series = subset.set_index(
        "event_date"
    )["difference"]

    return np.array([
        series.get(date, np.nan)
        for date in available_dates
    ], dtype=float)


# ==================================================
# MOVING-BLOCK BOOTSTRAP
# ==================================================

def bootstrap_statistic(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    if n < BLOCK_LENGTH:
        return np.nan, np.nan, np.nan

    observed = np.nanmean(values)

    bootstrap_means = []
    null_means = []

    # Centre the observations under the null hypothesis
    # of a zero population mean.
    centred = values - observed

    max_start = n - BLOCK_LENGTH

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = []

        while len(indices) < n:

            start = rng.integers(
                0, max_start + 1
            )

            indices.extend(
                range(start, start + BLOCK_LENGTH)
            )

        indices = indices[:n]

        sample = values[indices]
        null_sample = centred[indices]

        if np.isfinite(sample).any():
            bootstrap_means.append(
                np.nanmean(sample)
            )

        if np.isfinite(null_sample).any():
            null_means.append(
                np.nanmean(null_sample)
            )

    bootstrap_means = np.asarray(bootstrap_means)
    null_means = np.asarray(null_means)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    p_value = (
        1 + np.sum(
            np.abs(null_means) >= abs(observed)
        )
    ) / (len(null_means) + 1)

    return lower, upper, p_value


# ==================================================
# POPULATION RESULTS
# ==================================================

print("\nSEQUENCE VS ISOLATED RESULTS")
print("----------------------------")

population_results = []

for direction in ["bearish", "bullish"]:

    for horizon in HORIZONS:

        for population in ["sequence", "isolated"]:

            values = make_panel(
                direction,
                horizon,
                population
            )

            lower, upper, p_value = bootstrap_statistic(
                values
            )

            population_results.append({

                "direction": direction,
                "horizon": horizon,
                "population": population,

                "dates": int(
                    np.isfinite(values).sum()
                ),

                "mean_difference": np.nanmean(values),

                "ci_lower": lower,
                "ci_upper": upper,

                "p_value": p_value
            })

population_df = pd.DataFrame(
    population_results
)

print(
    population_df.round(4).to_string(index=False)
)

# ==================================================
# DIRECT SEQUENCE VS ISOLATED COMPARISON
# ==================================================

print("\nSEQUENCE MINUS ISOLATED COMPARISON")
print("-----------------------------------")

comparison_results = []

for direction in ["bearish", "bullish"]:

    for horizon in HORIZONS:

        sequence = make_panel(
            direction,
            horizon,
            "sequence"
        )

        isolated = make_panel(
            direction,
            horizon,
            "isolated"
        )

        # Both populations are resampled using the same
        # trading-date blocks to preserve date dependence.

        valid_sequence = np.isfinite(sequence)
        valid_isolated = np.isfinite(isolated)

        observed = (
            np.nanmean(sequence) -
            np.nanmean(isolated)
        )

        n = len(available_dates)

        bootstrap_differences = []
        null_differences = []

        centred_sequence = sequence - np.nanmean(sequence)
        centred_isolated = isolated - np.nanmean(isolated)

        max_start = n - BLOCK_LENGTH

        for _ in range(BOOTSTRAP_ITERATIONS):

            indices = []

            while len(indices) < n:

                start = rng.integers(
                    0, max_start + 1
                )

                indices.extend(
                    range(start, start + BLOCK_LENGTH)
                )

            indices = indices[:n]

            seq_sample = sequence[indices]
            iso_sample = isolated[indices]

            seq_null = centred_sequence[indices]
            iso_null = centred_isolated[indices]

            if (
                np.isfinite(seq_sample).any() and
                np.isfinite(iso_sample).any()
            ):

                bootstrap_differences.append(
                    np.nanmean(seq_sample) -
                    np.nanmean(iso_sample)
                )

                null_differences.append(
                    np.nanmean(seq_null) -
                    np.nanmean(iso_null)
                )

        bootstrap_differences = np.asarray(
            bootstrap_differences
        )

        null_differences = np.asarray(
            null_differences
        )

        lower, upper = np.percentile(
            bootstrap_differences,
            [2.5, 97.5]
        )

        p_value = (
            1 + np.sum(
                np.abs(null_differences) >= abs(observed)
            )
        ) / (len(null_differences) + 1)

        comparison_results.append({

            "direction": direction,
            "horizon": horizon,

            "sequence_mean": np.nanmean(sequence),
            "isolated_mean": np.nanmean(isolated),

            "sequence_minus_isolated": observed,

            "sequence_dates": int(valid_sequence.sum()),
            "isolated_dates": int(valid_isolated.sum()),

            "ci_lower": lower,
            "ci_upper": upper,

            "p_value": p_value
        })

comparison_df = pd.DataFrame(
    comparison_results
)

print(
    comparison_df.round(4).to_string(index=False)
)

# ==================================================
# HOLM CORRECTION FOR POPULATION COMPARISONS
# ==================================================

def holm_adjust(p_values):

    p_values = np.asarray(p_values, dtype=float)

    m = len(p_values)
    order = np.argsort(p_values)

    adjusted = np.empty(m)
    running_max = 0.0

    for rank, index in enumerate(order):

        value = (m - rank) * p_values[index]

        running_max = max(running_max, value)

        adjusted[index] = min(running_max, 1.0)

    return adjusted


comparison_df["holm_adjusted_p"] = holm_adjust(
    comparison_df["p_value"].to_numpy()
)

print("\nHOLM-ADJUSTED POPULATION COMPARISONS")
print("------------------------------------")

print(
    comparison_df[
        [
            "direction",
            "horizon",
            "sequence_minus_isolated",
            "ci_lower",
            "ci_upper",
            "p_value",
            "holm_adjusted_p"
        ]
    ].round(4).to_string(index=False)
)

# ==================================================
# SAVE RESULTS
# ==================================================

population_df.to_csv(
    "data/sweep_sequence_population_results.csv",
    index=False
)

comparison_df.to_csv(
    "data/sweep_sequence_comparison_results.csv",
    index=False
)

print("\nSaved files:")
print("data/sweep_sequence_population_results.csv")
print("data/sweep_sequence_comparison_results.csv")

print("\nAnalysis complete.")
