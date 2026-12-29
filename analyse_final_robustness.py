
import pandas as pd
import numpy as np

# ==================================================
# SETTINGS
# ==================================================

HORIZONS = [5, 10, 15, 20]
MIN_CONTROLS = 100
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
bars["date"] = bars["datetime_et"].dt.strftime("%Y-%m-%d")
bars["time"] = bars["datetime_et"].dt.strftime("%H:%M")

events["date"] = events["date"].astype(str)

# ==================================================
# BUILD LOOKUPS
# ==================================================

print("Building lookups...")

bar_lookup = {
    row.datetime_et: row
    for row in bars.itertuples(index=False)
}

available_dates = sorted(events["date"].unique())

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
# CONTROL CONTAMINATION
# ==================================================

print("Identifying contaminated controls...")

contaminated_controls = set()

for sweep_time in sweep_timestamps:

    for i in range(1, 21):

        previous_time = sweep_time - pd.Timedelta(minutes=i)

        if previous_time.date() == sweep_time.date():

            contaminated_controls.add((
                previous_time.strftime("%Y-%m-%d"),
                previous_time.strftime("%H:%M")
            ))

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


print("Building return cache...")

return_cache = {}

for i, row in enumerate(bars.itertuples(index=False)):

    key = (row.date, row.time)

    if key not in return_cache:
        return_cache[key] = get_returns(*key)

    if i % 200000 == 0:
        print(f"Processed {i:,} bars.")

# ==================================================
# BUILD EVENT LIST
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

# ==================================================
# EVENT WINDOW OVERLAP AUDIT
# ==================================================

print("Auditing forward event-window overlap...")

event_overlap = {}

for event in sweep_events:

    event_time = pd.Timestamp(
        f"{event['date']} {event['time']}"
    )

    overlaps = any(
        event_time < sweep_time <=
        event_time + pd.Timedelta(minutes=20)
        for sweep_time in sweep_timestamps
    )

    event_overlap[
        (event["date"], event["time"], event["direction"])
    ] = overlaps

overlap_count = sum(event_overlap.values())

print(f"Original events: {len(sweep_events)}")
print(
    f"Events followed by another sweep within 20m: "
    f"{overlap_count}"
)

# ==================================================
# WALK-FORWARD ANALYSIS
# ==================================================

print("Running walk-forward analysis...")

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

        if control_date >= event_date:
            break

        control_key = (control_date, event_time)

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

    overlaps = event_overlap[
        (event_date, event_time, direction)
    ]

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
            "control_count": len(historical_controls),
            "overlapping_event": overlaps
        })

    if event_number % 100 == 0:
        print(f"Processed events: {event_number}")

output = pd.DataFrame(results)

output.to_csv(
    "data/final_robustness_event_results.csv",
    index=False
)

# ==================================================
# DAILY AGGREGATION
# ==================================================

# Average multiple events on the same date before
# conducting statistical inference.

daily = output.groupby(
    ["event_date", "direction", "horizon"]
)["difference"].mean().reset_index()

# ==================================================
# MOVING-BLOCK BOOTSTRAP
# ==================================================

def moving_block_bootstrap(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    if n < BLOCK_LENGTH:
        return np.nan, np.nan, np.nan

    bootstrap_means = []

    max_start = n - BLOCK_LENGTH

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = []

        while len(indices) < n:

            start = rng.integers(0, max_start + 1)

            block = list(
                range(start, start + BLOCK_LENGTH)
            )

            indices.extend(block)

        indices = indices[:n]

        sample = values[indices]
        sample = sample[np.isfinite(sample)]

        if len(sample) > 0:
            bootstrap_means.append(sample.mean())

    bootstrap_means = np.asarray(bootstrap_means)

    lower, upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    observed = np.nanmean(values)

    # Null distribution: centre the observed daily values
    # around zero before resampling.
    centred = values - observed

    null_means = []

    for _ in range(BOOTSTRAP_ITERATIONS):

        indices = []

        while len(indices) < n:

            start = rng.integers(0, max_start + 1)

            indices.extend(
                range(start, start + BLOCK_LENGTH)
            )

        indices = indices[:n]

        sample = centred[indices]
        sample = sample[np.isfinite(sample)]

        if len(sample) > 0:
            null_means.append(sample.mean())

    null_means = np.asarray(null_means)

    p_value = (
        1 + np.sum(
            np.abs(null_means) >= abs(observed)
        )
    ) / (len(null_means) + 1)

    return lower, upper, p_value


# ==================================================
# BUILD COMPLETE TRADING-DATE PANELS
# ==================================================

# Use all available session dates, preserving missing dates
# as NaN rather than treating them as zero returns.

def make_daily_panel(data, direction, horizon):

    subset = data[
        (data["direction"] == direction) &
        (data["horizon"] == horizon)
    ]

    series = subset.set_index("event_date")["difference"]

    return np.array([
        series.get(date, np.nan)
        for date in available_dates
    ], dtype=float)


# ==================================================
# DIRECTIONAL RESULTS
# ==================================================

print("\nMOVING-BLOCK BOOTSTRAP RESULTS")
print("--------------------------------")

directional_results = []

for direction in ["bearish", "bullish"]:

    for horizon in HORIZONS:

        values = make_daily_panel(
            daily, direction, horizon
        )

        observed = np.nanmean(values)

        lower, upper, p_value = moving_block_bootstrap(
            values
        )

        directional_results.append({
            "direction": direction,
            "horizon": horizon,
            "dates": int(np.isfinite(values).sum()),
            "mean_difference": observed,
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value
        })

directional_df = pd.DataFrame(directional_results)

print(
    directional_df.round(4).to_string(index=False)
)

# ==================================================
# BEARISH MINUS BULLISH ASYMMETRY
# ==================================================

print("\nMOVING-BLOCK ASYMMETRY RESULTS")
print("--------------------------------")

asymmetry_results = []

for horizon in HORIZONS:

    bearish = make_daily_panel(
        daily, "bearish", horizon
    )

    bullish = make_daily_panel(
        daily, "bullish", horizon
    )

    paired = np.isfinite(bearish) & np.isfinite(bullish)

    differences = np.full(
        len(available_dates), np.nan
    )

    differences[paired] = (
        bearish[paired] - bullish[paired]
    )

    observed = np.nanmean(differences)

    lower, upper, p_value = moving_block_bootstrap(
        differences
    )

    asymmetry_results.append({
        "horizon": horizon,
        "paired_dates": int(paired.sum()),
        "bearish_minus_bullish": observed,
        "ci_lower": lower,
        "ci_upper": upper,
        "raw_p_value": p_value
    })

asymmetry_df = pd.DataFrame(asymmetry_results)

# ==================================================
# HOLM MULTIPLE-TESTING CORRECTION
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


asymmetry_df["holm_adjusted_p"] = holm_adjust(
    asymmetry_df["raw_p_value"].to_numpy()
)

print(
    asymmetry_df.round(4).to_string(index=False)
)

# ==================================================
# EVENT-OVERLAP SENSITIVITY
# ==================================================

print("\nEVENT-OVERLAP SENSITIVITY")
print("--------------------------")

clean_output = output[
    output["overlapping_event"] == False
].copy()

clean_daily = clean_output.groupby(
    ["event_date", "direction", "horizon"]
)["difference"].mean().reset_index()

overlap_results = []

for direction in ["bearish", "bullish"]:

    for horizon in HORIZONS:

        full_values = make_daily_panel(
            daily, direction, horizon
        )

        clean_values = make_daily_panel(
            clean_daily, direction, horizon
        )

        overlap_results.append({
            "direction": direction,
            "horizon": horizon,
            "full_mean": np.nanmean(full_values),
            "no_overlap_mean": np.nanmean(clean_values),
            "events_removed": output[
    (output["direction"] == direction) &
    (output["overlapping_event"] == True)
][["event_date", "event_time"]].drop_duplicates().shape[0]
          
        })

overlap_df = pd.DataFrame(overlap_results)

print(
    overlap_df.round(4).to_string(index=False)
)

# ==================================================
# SAVE OUTPUTS
# ==================================================

directional_df.to_csv(
    "data/final_robustness_directional.csv",
    index=False
)

asymmetry_df.to_csv(
    "data/final_robustness_asymmetry.csv",
    index=False
)

overlap_df.to_csv(
    "data/final_robustness_overlap_sensitivity.csv",
    index=False
)

print("\nSaved files:")
print("data/final_robustness_event_results.csv")
print("data/final_robustness_directional.csv")
print("data/final_robustness_asymmetry.csv")
print("data/final_robustness_overlap_sensitivity.csv")

print("\nAnalysis complete.")
