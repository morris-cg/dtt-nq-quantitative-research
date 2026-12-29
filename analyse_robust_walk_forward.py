
import pandas as pd
import numpy as np

# ==================================================
# SETTINGS
# ==================================================

HORIZONS = [5, 10, 15, 20]
MIN_CONTROLS = 100
BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 42

# ==================================================
# LOAD DATA
# ==================================================

bars = pd.read_csv("data/NQ_1min_research.csv")
events = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])

# Explicitly create date and time columns.
bars["date"] = bars["datetime_et"].dt.strftime("%Y-%m-%d")
bars["time"] = bars["datetime_et"].dt.strftime("%H:%M")

events["date"] = events["date"].astype(str)

# ==================================================
# BUILD LOOKUPS
# ==================================================

print("Building bar lookup...")

bar_lookup = {
    row.datetime_et: row
    for row in bars.itertuples(index=False)
}

# All detected sweep timestamps, regardless of direction.
sweep_timestamps = set()

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_timestamps.add(
            pd.Timestamp(f"{row.date} {row.bearish_time}")
        )

    if row.bullish_sweep == 1:
        sweep_timestamps.add(
            pd.Timestamp(f"{row.date} {row.bullish_time}")
        )

# ==================================================
# IDENTIFY CONTAMINATED CONTROL MINUTES
# ==================================================

print("Identifying contaminated controls...")

# A control is contaminated if another detected sweep
# occurs during its next 20 minutes.

contaminated_controls = set()

for sweep_time in sweep_timestamps:

    for i in range(1, 21):

        previous_time = sweep_time - pd.Timedelta(minutes=i)

        # Keep controls within the same calendar date.
        if previous_time.date() == sweep_time.date():

            contaminated_controls.add((
                previous_time.strftime("%Y-%m-%d"),
                previous_time.strftime("%H:%M")
            ))

print(
    f"Contaminated control timestamps: "
    f"{len(contaminated_controls):,}"
)

# ==================================================
# FORWARD RETURNS
# ==================================================

def get_returns(date, time):

    entry_time = pd.Timestamp(f"{date} {time}")
    entry = bar_lookup.get(entry_time)

    if entry is None:
        return None

    future = []

    for i in range(1, 21):

        bar = bar_lookup.get(
            entry_time + pd.Timedelta(minutes=i)
        )

        if bar is None:
            return None

        if bar.segment_id != entry.segment_id:
            return None

        future.append(bar)

    return {
        h: future[h - 1].close - entry.close
        for h in HORIZONS
    }

# ==================================================
# CACHE VALID RETURNS
# ==================================================

print("Building return cache...")

return_cache = {}

for i, row in enumerate(bars.itertuples(index=False)):

    key = (row.date, row.time)

    if key not in return_cache:
        return_cache[key] = get_returns(*key)

    if i % 200000 == 0:
        print(f"Processed {i:,} bars.")

# ==================================================
# BUILD EVENTS
# ==================================================

sweep_events = []

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_events.append({
            "date": row.date,
            "time": row.bearish_time,
            "direction": "bearish"
        })

    if row.bullish_sweep == 1:
        sweep_events.append({
            "date": row.date,
            "time": row.bullish_time,
            "direction": "bullish"
        })

# Unique trading dates available for historical controls.
available_dates = sorted(events["date"].unique())

# ==================================================
# WALK-FORWARD CONTROL ANALYSIS
# ==================================================

print("Running strict walk-forward analysis...")

results = []

for event_number, event in enumerate(sweep_events):

    event_date = event["date"]
    event_time = event["time"]
    direction = event["direction"]

    sweep_returns = return_cache.get(
        (event_date, event_time)
    )

    if sweep_returns is None:
        continue

    sign = -1 if direction == "bearish" else 1

    historical_controls = []

    for control_date in available_dates:

        # Strictly historical dates only.
        if control_date >= event_date:
            break

        control_key = (control_date, event_time)

        # Exclude the control if it is itself a sweep
        # or if another sweep occurs within its next 20 minutes.
        if control_key in contaminated_controls:
            continue

        control_timestamp = pd.Timestamp(
            f"{control_date} {event_time}"
        )

        if control_timestamp in sweep_timestamps:
            continue

        control_returns = return_cache.get(control_key)

        if control_returns is None:
            continue

        historical_controls.append(control_returns)

    if len(historical_controls) < MIN_CONTROLS:
        continue

    for horizon in HORIZONS:

        average_control = np.mean([
            r[horizon] for r in historical_controls
        ])

        sweep_return = sign * sweep_returns[horizon]
        control_return = sign * average_control

        results.append({
            "event_date": event_date,
            "event_time": event_time,
            "direction": direction,
            "horizon": horizon,
            "sweep_return": sweep_return,
            "control_return": control_return,
            "difference": sweep_return - control_return,
            "control_count": len(historical_controls)
        })

    if event_number % 100 == 0:
        print(f"Processed events: {event_number}")

# ==================================================
# SAVE RESULTS
# ==================================================

output = pd.DataFrame(results)

output.to_csv(
    "data/robust_walk_forward_outcomes.csv",
    index=False
)

# ==================================================
# DATE-CLUSTERED BOOTSTRAP
# ==================================================

def bootstrap_mean_ci(values, rng):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return np.nan, np.nan

    samples = rng.choice(
        values,
        size=(BOOTSTRAP_ITERATIONS, len(values)),
        replace=True
    )

    bootstrap_means = samples.mean(axis=1)

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return lower, upper


rng = np.random.default_rng(RANDOM_SEED)

print("\nROBUST WALK-FORWARD ANALYSIS")
print("----------------------------")

print(f"Original events: {len(sweep_events)}")
print(f"Matched event observations: {len(output)}")

if output.empty:
    print("No events passed the matching requirements.")

else:

    print("\nRESULTS")

    summary = output.groupby(
        ["direction", "horizon"]
    )[
        [
            "sweep_return",
            "control_return",
            "difference",
            "control_count"
        ]
    ].mean().round(3)

    print(summary)

    # One observation per trading date, direction and horizon.
    daily = output.groupby(
        ["event_date", "direction", "horizon"]
    )["difference"].mean().reset_index()

    # ----------------------------------------------
    # CONFIDENCE INTERVALS BY DIRECTION
    # ----------------------------------------------

    print("\nDATE-CLUSTERED 95% CONFIDENCE INTERVALS")
    print("---------------------------------------")

    ci_results = []

    for direction in ["bearish", "bullish"]:

        for horizon in HORIZONS:

            subset = daily[
                (daily["direction"] == direction) &
                (daily["horizon"] == horizon)
            ]

            values = subset["difference"].to_numpy()

            lower, upper = bootstrap_mean_ci(
                values, rng
            )

            ci_results.append({
                "direction": direction,
                "horizon": horizon,
                "mean_difference": values.mean(),
                "dates": len(values),
                "ci_lower": lower,
                "ci_upper": upper
            })

    ci_df = pd.DataFrame(ci_results)

    print(
        ci_df.round(3).to_string(index=False)
    )

    # ----------------------------------------------
    # BEARISH VS BULLISH ASYMMETRY
    # ----------------------------------------------

    print("\nBEARISH MINUS BULLISH ASYMMETRY")
    print("--------------------------------")

    paired = daily.pivot_table(
        index=["event_date", "horizon"],
        columns="direction",
        values="difference"
    ).dropna(subset=["bearish", "bullish"])

    asymmetry_results = []

    for horizon in HORIZONS:

        subset = paired[
            paired.index.get_level_values("horizon") == horizon
        ]

        differences = (
            subset["bearish"] - subset["bullish"]
        ).to_numpy()

        lower, upper = bootstrap_mean_ci(
            differences, rng
        )

        asymmetry_results.append({
            "horizon": horizon,
            "paired_dates": len(differences),
            "bearish_minus_bullish": differences.mean(),
            "ci_lower": lower,
            "ci_upper": upper
        })

    asymmetry_df = pd.DataFrame(asymmetry_results)

    print(
        asymmetry_df.round(3).to_string(index=False)
    )

    # ----------------------------------------------
    # EVENT COUNTS
    # ----------------------------------------------

    print("\nEVENT COUNTS")

    print(
        output.groupby("direction")["event_date"]
        .nunique()
    )

    # ----------------------------------------------
    # SAVE STATISTICAL OUTPUTS
    # ----------------------------------------------

    ci_df.to_csv(
        "data/robust_walk_forward_confidence_intervals.csv",
        index=False
    )

    asymmetry_df.to_csv(
        "data/robust_walk_forward_asymmetry.csv",
        index=False
    )

print("\nSaved:")
print("data/robust_walk_forward_outcomes.csv")
print("data/robust_walk_forward_confidence_intervals.csv")
print("data/robust_walk_forward_asymmetry.csv")
print("\nAnalysis complete.")
