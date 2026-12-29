
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

HORIZONS = [5, 10, 15, 20]
BLOCK_LENGTH = 5
BOOTSTRAP_ITERATIONS = 10000
MINIMUM_CONTROLS = 30
RANDOM_SEED = 42

rng = np.random.default_rng(RANDOM_SEED)

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")

bars = pd.read_csv("data/NQ_1min_research.csv")
sequences = pd.read_csv("data/sweep_sequence_details.csv")
sweeps = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
bars["session_date"] = bars["session_date"].astype(str)

sequences["date"] = sequences["date"].astype(str)
sequences["second_time"] = pd.to_datetime(
    sequences["second_time"]
)

sweeps["date"] = sweeps["date"].astype(str)

# Only retain valid sequence events.
sequences = sequences.dropna(
    subset=["second_time", "second_direction"]
).copy()

print(f"One-minute bars: {len(bars)}")
print(f"Trading dates: {bars['session_date'].nunique()}")
print(f"Sequence events: {len(sequences)}")

# ============================================================
# BUILD BAR LOOKUP
# ============================================================

print("\nBuilding timestamp lookup...")

bar_lookup = {}

for row in bars.itertuples(index=False):

    bar_lookup[row.datetime_et] = {
        "open": row.open,
        "high": row.high,
        "low": row.low,
        "close": row.close,
        "segment_id": row.segment_id,
        "session_date": row.session_date
    }

# ============================================================
# BUILD SWEEP TIMESTAMP SET
# ============================================================

sweep_timestamps = set()

for row in sweeps.itertuples(index=False):

    if row.bearish_sweep == 1 and pd.notna(row.bearish_time):

        timestamp = pd.Timestamp(
            f"{row.date} {row.bearish_time}"
        )

        sweep_timestamps.add(timestamp)

    if row.bullish_sweep == 1 and pd.notna(row.bullish_time):

        timestamp = pd.Timestamp(
            f"{row.date} {row.bullish_time}"
        )

        sweep_timestamps.add(timestamp)

# ============================================================
# METRIC CALCULATION
# ============================================================

def calculate_metrics(timestamp, direction, horizon):

    entry_bar = bar_lookup.get(timestamp)

    if entry_bar is None:
        return None

    entry_price = entry_bar["close"]
    segment_id = entry_bar["segment_id"]

    future_bars = []

    for minute in range(1, horizon + 1):

        future_timestamp = (
            timestamp + pd.Timedelta(minutes=minute)
        )

        future_bar = bar_lookup.get(future_timestamp)

        if future_bar is None:
            return None

        if future_bar["segment_id"] != segment_id:
            return None

        if future_bar["session_date"] != entry_bar["session_date"]:
            return None

        future_bars.append(future_bar)

    closes = np.array(
        [entry_price] +
        [bar["close"] for bar in future_bars],
        dtype=float
    )

    highs = np.array(
        [bar["high"] for bar in future_bars],
        dtype=float
    )

    lows = np.array(
        [bar["low"] for bar in future_bars],
        dtype=float
    )

    price_changes = np.diff(closes)

    net_return = closes[-1] - entry_price

    absolute_return = abs(net_return)

    direction_sign = (
        1 if direction == "bullish" else -1
    )

    directional_return = direction_sign * net_return

    total_absolute_movement = np.sum(
        np.abs(price_changes)
    )

    directional_efficiency = (
        abs(net_return) / total_absolute_movement
        if total_absolute_movement > 0
        else 0.0
    )

    realised_volatility = np.sqrt(
        np.sum(price_changes ** 2)
    )

    if direction == "bullish":

        mfe = np.max(highs) - entry_price
        mae = entry_price - np.min(lows)

    else:

        mfe = entry_price - np.min(lows)
        mae = np.max(highs) - entry_price

    return {
        "absolute_return": absolute_return,
        "directional_return": directional_return,
        "realised_volatility": realised_volatility,
        "total_absolute_movement": total_absolute_movement,
        "directional_efficiency": directional_efficiency,
        "mfe": mfe,
        "mae": mae
    }


# ============================================================
# CONTROL ELIGIBILITY
# ============================================================

def has_future_sweep(timestamp, horizon=20):

    for minute in range(0, horizon + 1):

        check_time = (
            timestamp + pd.Timedelta(minutes=minute)
        )

        if check_time in sweep_timestamps:
            return True

    return False


# ============================================================
# BUILD HISTORICAL CONTROL DATE INDEX
# ============================================================

print("\nPreparing historical control dates...")

available_dates = sorted(
    bars["session_date"].unique()
)

dates_before = {}

for date in available_dates:

    dates_before[date] = [
        previous_date
        for previous_date in available_dates
        if previous_date < date
    ]

# ============================================================
# CALCULATE SEQUENCE EVENTS AND CONTROLS
# ============================================================

print("\nCalculating sequence and control metrics...")

results = []

metric_names = [
    "absolute_return",
    "directional_return",
    "realised_volatility",
    "total_absolute_movement",
    "directional_efficiency",
    "mfe",
    "mae"
]

for index, event in sequences.iterrows():

    event_date = event["date"]
    event_time = event["second_time"]
    direction = event["second_direction"]
    sequence_type = event["sequence_type"]

    event_date_string = event_time.strftime("%Y-%m-%d")
    clock_time = event_time.strftime("%H:%M")

    # Confirm that the event date agrees with its timestamp.
    if event_date != event_date_string:
        continue

    for horizon in HORIZONS:

        event_metrics = calculate_metrics(
            event_time,
            direction,
            horizon
        )

        if event_metrics is None:
            continue

        # Historical controls: strictly earlier dates,
        # same clock minute, same directional convention.

        control_metrics = []

        for control_date in dates_before.get(event_date, []):

            control_time = pd.Timestamp(
                f"{control_date} {clock_time}"
            )

            if control_time not in bar_lookup:
                continue

            if has_future_sweep(control_time, 20):
                continue

            metrics = calculate_metrics(
                control_time,
                direction,
                horizon
            )

            if metrics is not None:
                control_metrics.append(metrics)

        if len(control_metrics) < MINIMUM_CONTROLS:
            continue

        control_average = {
            metric: np.mean([
                control[metric]
                for control in control_metrics
            ])
            for metric in metric_names
        }

        result = {
            "date": event_date,
            "second_time": event_time,
            "direction": direction,
            "sequence_type": sequence_type,
            "horizon": horizon,
            "control_count": len(control_metrics)
        }

        for metric in metric_names:

            result[f"sequence_{metric}"] = (
                event_metrics[metric]
            )

            result[f"control_{metric}"] = (
                control_average[metric]
            )

            result[f"difference_{metric}"] = (
                event_metrics[metric] -
                control_average[metric]
            )

        results.append(result)

    if (index + 1) % 50 == 0:
        print(f"Processed {index + 1} sequence events.")

results = pd.DataFrame(results)

if results.empty:
    raise ValueError(
        "No matched events. Check timestamps and control eligibility."
    )

results.to_csv(
    "data/sweep_sequence_volatility_event_results.csv",
    index=False
)

print(f"\nMatched event-horizon observations: {len(results)}")

# ============================================================
# SUMMARY: SEQUENCE VS HISTORICAL CONTROLS
# ============================================================

print("\nSEQUENCE VS HISTORICAL CONTROL RESULTS")
print("--------------------------------------")

summary_rows = []

for horizon in HORIZONS:

    subset = results[
        results["horizon"] == horizon
    ]

    for metric in metric_names:

        sequence_mean = subset[
            f"sequence_{metric}"
        ].mean()

        control_mean = subset[
            f"control_{metric}"
        ].mean()

        difference_mean = subset[
            f"difference_{metric}"
        ].mean()

        summary_rows.append({

            "horizon": horizon,
            "metric": metric,
            "observations": len(subset),
            "dates": subset["date"].nunique(),
            "sequence_mean": sequence_mean,
            "control_mean": control_mean,
            "difference": difference_mean
        })

summary = pd.DataFrame(summary_rows)

print(
    summary.round(4).to_string(index=False)
)

summary.to_csv(
    "data/sweep_sequence_volatility_summary.csv",
    index=False
)

# ============================================================
# SEQUENCE TYPE BREAKDOWN
# ============================================================

print("\nSEQUENCE TYPE BREAKDOWN")
print("-----------------------")

type_summary = results.groupby(
    ["sequence_type", "horizon"]
).agg(
    observations=("date", "size"),
    dates=("date", "nunique"),
    directional_return=("sequence_directional_return", "mean"),
    absolute_return=("sequence_absolute_return", "mean"),
    realised_volatility=("sequence_realised_volatility", "mean"),
    directional_efficiency=("sequence_directional_efficiency", "mean"),
    control_directional_return=("control_directional_return", "mean"),
    control_volatility=("control_realised_volatility", "mean")
).reset_index()

print(
    type_summary.round(4).to_string(index=False)
)

type_summary.to_csv(
    "data/sweep_sequence_volatility_by_type.csv",
    index=False
)

# ============================================================
# DATE-LEVEL MOVING-BLOCK BOOTSTRAP
# ============================================================

print("\nDATE-LEVEL MOVING-BLOCK BOOTSTRAP")
print("---------------------------------")

def moving_block_bootstrap(values):

    values = np.asarray(values, dtype=float)

    n = len(values)

    observed = np.nanmean(values)

    if np.isfinite(values).sum() < BLOCK_LENGTH:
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


bootstrap_rows = []

# Aggregate multiple events on the same date before
# statistical inference.

for horizon in HORIZONS:

    subset = results[
        results["horizon"] == horizon
    ]

    for metric in metric_names:

        daily = subset.groupby("date")[
            f"difference_{metric}"
        ].mean()

        panel = np.array([
            daily.get(date, np.nan)
            for date in available_dates
        ], dtype=float)

        lower, upper, p_value = moving_block_bootstrap(
            panel
        )

        bootstrap_rows.append({

            "horizon": horizon,
            "metric": metric,
            "dates": int(np.isfinite(panel).sum()),
            "mean_difference": np.nanmean(panel),
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value
        })

bootstrap_results = pd.DataFrame(
    bootstrap_rows
)

print(
    bootstrap_results.round(4).to_string(index=False)
)

bootstrap_results.to_csv(
    "data/sweep_sequence_volatility_bootstrap.csv",
    index=False
)

# ============================================================
# FINISH
# ============================================================

print("\nSaved files:")
print("data/sweep_sequence_volatility_event_results.csv")
print("data/sweep_sequence_volatility_summary.csv")
print("data/sweep_sequence_volatility_by_type.csv")
print("data/sweep_sequence_volatility_bootstrap.csv")

print("\nAnalysis complete.")
