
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
# LOAD DATA
# ==================================================

print("Loading data...")

bars = pd.read_csv("data/NQ_1min_research.csv")
events = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
events["date"] = events["date"].astype(str)

bars = bars.sort_values("datetime_et").reset_index(drop=True)

bar_lookup = bars.set_index("datetime_et")

print(f"One-minute bars: {len(bars)}")
print(f"Trading dates: {events['date'].nunique()}")

# ==================================================
# RECONSTRUCT SWEEP EVENTS
# ==================================================

sweep_events = []

for _, row in events.iterrows():

    date = row["date"]

    if row["bearish_sweep"] == 1:

        sweep_events.append({
            "date": date,
            "time": row["bearish_time"],
            "direction": "bearish"
        })

    if row["bullish_sweep"] == 1:

        sweep_events.append({
            "date": date,
            "time": row["bullish_time"],
            "direction": "bullish"
        })

sweep_events = pd.DataFrame(sweep_events)

sweep_events["datetime"] = pd.to_datetime(
    sweep_events["date"] + " " + sweep_events["time"]
)

# Chronological ordering
sweep_events = sweep_events.sort_values(
    ["date", "datetime"]
).reset_index(drop=True)

# ==================================================
# IDENTIFY TWO-SWEEP SEQUENCES
# ==================================================

sequences = []

for date, day in sweep_events.groupby("date"):

    day = day.sort_values("datetime").reset_index(drop=True)

    # Only analyse dates containing both first sweep types.
    if len(day) != 2:
        continue

    first = day.iloc[0]
    second = day.iloc[1]

    if first["datetime"] == second["datetime"]:
        continue

    first_time = first["datetime"]
    second_time = second["datetime"]

    if first_time not in bar_lookup.index:
        continue

    if second_time not in bar_lookup.index:
        continue

    first_bar = bar_lookup.loc[first_time]
    second_bar = bar_lookup.loc[second_time]

    # Ensure the first and second events belong to
    # the same continuous data segment.
    if first_bar["segment_id"] != second_bar["segment_id"]:
        continue

    sequences.append({

        "date": date,

        "first_direction": first["direction"],
        "second_direction": second["direction"],

        "first_time": first_time,
        "second_time": second_time,

        "minutes_between": (
            second_time - first_time
        ).total_seconds() / 60,

        "first_close": first_bar["close"],
        "second_close": second_bar["close"],

        "first_segment": first_bar["segment_id"]

    })

sequences = pd.DataFrame(sequences)

print("\nSEQUENCE IDENTIFICATION")
print("-----------------------")

print(f"Total sequences: {len(sequences)}")

# ==================================================
# SEQUENCE CLASSIFICATION
# ==================================================

sequences["sequence_type"] = (
    sequences["first_direction"] +
    "_to_" +
    sequences["second_direction"]
)

sequences["raw_price_change"] = (
    sequences["second_close"] -
    sequences["first_close"]
)

# Direction-adjusted movement between sweeps.
# Positive = favourable to the FIRST sweep direction.

sequences["first_direction_move"] = np.where(
    sequences["first_direction"] == "bearish",
    -sequences["raw_price_change"],
    sequences["raw_price_change"]
)

print("\nSEQUENCE TYPE COUNTS")
print("--------------------")

print(
    sequences["sequence_type"]
    .value_counts()
    .sort_index()
)

# ==================================================
# TIME BETWEEN SWEEPS
# ==================================================

print("\nTIME BETWEEN SWEEPS")
print("-------------------")

print(
    sequences.groupby("sequence_type")[
        "minutes_between"
    ].agg(["count", "mean", "median", "min", "max"])
)

# ==================================================
# PRICE MOVEMENT BETWEEN SWEEPS
# ==================================================

print("\nPRICE MOVEMENT BETWEEN SWEEPS")
print("-----------------------------")

print(
    sequences.groupby("sequence_type")[
        "first_direction_move"
    ].agg(["count", "mean", "median", "std"])
)

# ==================================================
# SECOND SWEEP FORWARD RETURNS
# ==================================================

results = []

for _, sequence in sequences.iterrows():

    entry_time = sequence["second_time"]
    entry_price = sequence["second_close"]
    segment = sequence["first_segment"]

    direction = sequence["second_direction"]

    for horizon in HORIZONS:

        expected_times = pd.date_range(
            start=entry_time + pd.Timedelta(minutes=1),
            periods=horizon,
            freq="min"
        )

        # Require every expected minute to exist.
        if not all(t in bar_lookup.index for t in expected_times):
            continue

        future_bars = bar_lookup.loc[expected_times]

        # Do not cross data gaps or continuity segments.
        if not (future_bars["segment_id"] == segment).all():
            continue

        exit_price = future_bars.iloc[-1]["close"]

        raw_return = exit_price - entry_price

        # Positive = favourable to SECOND sweep direction.
        directional_return = (
            -raw_return if direction == "bearish"
            else raw_return
        )

        results.append({

            "date": sequence["date"],

            "sequence_type": sequence["sequence_type"],

            "first_direction": sequence["first_direction"],
            "second_direction": direction,

            "first_time": sequence["first_time"],
            "second_time": entry_time,

            "minutes_between": sequence["minutes_between"],

            "horizon": horizon,

            "entry_price": entry_price,
            "exit_price": exit_price,

            "raw_return": raw_return,
            "directional_return": directional_return

        })

results = pd.DataFrame(results)

# ==================================================
# SECOND SWEEP OUTCOME SUMMARY
# ==================================================

print("\nSECOND SWEEP OUTCOMES")
print("---------------------")

summary = results.groupby(
    ["sequence_type", "horizon"]
).agg(

    observations=("directional_return", "count"),

    mean_return=("directional_return", "mean"),

    median_return=("directional_return", "median"),

    std_dev=("directional_return", "std"),

    win_rate=(
        "directional_return",
        lambda x: (x > 0).mean() * 100
    )

).reset_index()

print(summary.round(3).to_string(index=False))

# ==================================================
# DATE-LEVEL MOVING-BLOCK BOOTSTRAP
# ==================================================

print("\nBOOTSTRAP CONFIDENCE INTERVALS")
print("------------------------------")

# Use the complete chronological trading-date panel,
# including dates without a particular sequence type.

all_dates = sorted(events["date"].unique())

bootstrap_results = []

def moving_block_bootstrap(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    observed = np.nanmean(values)

    if n < BLOCK_LENGTH:
        return np.nan, np.nan, np.nan

    centred = values - observed

    bootstrap_means = []
    null_means = []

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


for sequence_type in sorted(
    results["sequence_type"].unique()
):

    for horizon in HORIZONS:

        subset = results[
            (results["sequence_type"] == sequence_type) &
            (results["horizon"] == horizon)
        ]

        daily_returns = subset.groupby(
            "date"
        )["directional_return"].mean()

        values = np.array([
            daily_returns.get(date, np.nan)
            for date in all_dates
        ], dtype=float)

        lower, upper, p_value = moving_block_bootstrap(
            values
        )

        bootstrap_results.append({

            "sequence_type": sequence_type,
            "horizon": horizon,

            "dates": int(np.isfinite(values).sum()),

            "mean_return": np.nanmean(values),

            "ci_lower": lower,
            "ci_upper": upper,

            "p_value": p_value

        })


bootstrap_df = pd.DataFrame(bootstrap_results)

print(
    bootstrap_df.round(4).to_string(index=False)
)

# ==================================================
# SAVE OUTPUTS
# ==================================================

sequences.to_csv(
    "data/sweep_sequence_details.csv",
    index=False
)

results.to_csv(
    "data/sweep_sequence_second_sweep_outcomes.csv",
    index=False
)

summary.to_csv(
    "data/sweep_sequence_second_sweep_summary.csv",
    index=False
)

bootstrap_df.to_csv(
    "data/sweep_sequence_second_sweep_bootstrap.csv",
    index=False
)

print("\nSaved files:")
print("data/sweep_sequence_details.csv")
print("data/sweep_sequence_second_sweep_outcomes.csv")
print("data/sweep_sequence_second_sweep_summary.csv")
print("data/sweep_sequence_second_sweep_bootstrap.csv")

print("\nAnalysis complete.")
