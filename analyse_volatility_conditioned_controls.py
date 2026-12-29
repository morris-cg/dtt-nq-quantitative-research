
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

HORIZONS = [5, 10, 15, 20]
MATCH_COUNT = 20
MINIMUM_CANDIDATES = 30

BLOCK_LENGTH = 5
BOOTSTRAP_ITERATIONS = 10000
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

dates = sorted(bars["session_date"].unique())
date_positions = {d: i for i, d in enumerate(dates)}

print("One-minute bars:", len(bars))
print("Trading dates:", len(dates))
print("Sequence events:", len(sequences))

# ============================================================
# BUILD TIMESTAMP LOOKUP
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
# IDENTIFY ALL DETECTED SWEEP TIMES
# ============================================================

sweep_timestamps = set()

for row in sweeps.itertuples(index=False):

    if row.bearish_sweep == 1 and pd.notna(row.bearish_time):
        sweep_timestamps.add(
            pd.Timestamp(f"{row.date} {row.bearish_time}")
        )

    if row.bullish_sweep == 1 and pd.notna(row.bullish_time):
        sweep_timestamps.add(
            pd.Timestamp(f"{row.date} {row.bullish_time}")
        )

# ============================================================
# PRE-EVENT MARKET FEATURES
# ============================================================

def calculate_pre_features(timestamp):

    window = []

    for offset in range(-20, 0):

        t = timestamp + pd.Timedelta(minutes=offset)
        bar = bar_lookup.get(t)

        if bar is None:
            return None

        window.append(bar)

    segment_ids = {bar["segment_id"] for bar in window}
    session_dates = {bar["session_date"] for bar in window}

    if len(segment_ids) != 1 or len(session_dates) != 1:
        return None

    closes = np.array(
        [bar["close"] for bar in window],
        dtype=float
    )

    highs = np.array(
        [bar["high"] for bar in window],
        dtype=float
    )

    lows = np.array(
        [bar["low"] for bar in window],
        dtype=float
    )

    changes = np.diff(closes)

    return {
        "pre_realised_volatility": np.sqrt(
            np.sum(changes ** 2)
        ),

        "pre_range": np.max(highs) - np.min(lows),

        "pre_total_movement": np.sum(
            np.abs(changes)
        ),

        "pre_absolute_net_return": abs(
            closes[-1] - closes[0]
        )
    }


# ============================================================
# FORWARD OUTCOME METRICS
# ============================================================

def calculate_forward_metrics(timestamp, direction, horizon):

    entry_bar = bar_lookup.get(timestamp)

    if entry_bar is None:
        return None

    entry_price = entry_bar["close"]
    segment_id = entry_bar["segment_id"]
    session_date = entry_bar["session_date"]

    future_bars = []

    for minute in range(1, horizon + 1):

        t = timestamp + pd.Timedelta(minutes=minute)
        bar = bar_lookup.get(t)

        if bar is None:
            return None

        if bar["segment_id"] != segment_id:
            return None

        if bar["session_date"] != session_date:
            return None

        future_bars.append(bar)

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

    changes = np.diff(closes)

    net_return = closes[-1] - entry_price

    absolute_movement = np.sum(np.abs(changes))

    efficiency = (
        abs(net_return) / absolute_movement
        if absolute_movement > 0
        else 0.0
    )

    direction_sign = 1 if direction == "bullish" else -1

    return {
        "absolute_return": abs(net_return),

        "directional_return": direction_sign * net_return,

        "realised_volatility": np.sqrt(
            np.sum(changes ** 2)
        ),

        "directional_efficiency": efficiency
    }


# ============================================================
# EXCLUDE CONTROLS WITH FUTURE SWEEPS
# ============================================================

def has_future_sweep(timestamp):

    for offset in range(0, 21):

        check_time = (
            timestamp + pd.Timedelta(minutes=offset)
        )

        if check_time in sweep_timestamps:
            return True

    return False


# ============================================================
# MATCHING FEATURES
# ============================================================

feature_names = [
    "pre_realised_volatility",
    "pre_range",
    "pre_total_movement",
    "pre_absolute_net_return"
]

outcome_names = [
    "absolute_return",
    "directional_return",
    "realised_volatility",
    "directional_efficiency"
]

# ============================================================
# PROCESS SEQUENCE EVENTS
# ============================================================

print("\nMatching volatility-conditioned controls...")

results = []

for index, event in sequences.iterrows():

    event_date = event["date"]
    timestamp = event["second_time"]
    direction = event["second_direction"]
    sequence_type = event["sequence_type"]

    if timestamp.strftime("%Y-%m-%d") != event_date:
        continue

    event_features = calculate_pre_features(timestamp)

    if event_features is None:
        continue

    previous_dates = dates[
        :date_positions[event_date]
    ]

    candidates = []

    for control_date in previous_dates:

        control_time = pd.Timestamp(
            f"{control_date} {timestamp.strftime('%H:%M')}"
        )

        if has_future_sweep(control_time):
            continue

        features = calculate_pre_features(control_time)

        if features is None:
            continue

        candidates.append({
            "timestamp": control_time,
            "features": features
        })

    if len(candidates) < MINIMUM_CANDIDATES:
        continue

    # --------------------------------------------------------
    # ROBUST STANDARDISATION
    # --------------------------------------------------------

    candidate_matrix = np.array([
        [candidate["features"][name] for name in feature_names]
        for candidate in candidates
    ], dtype=float)

    event_vector = np.array([
        event_features[name]
        for name in feature_names
    ], dtype=float)

    medians = np.median(candidate_matrix, axis=0)

    mads = np.median(
        np.abs(candidate_matrix - medians),
        axis=0
    )

    scales = 1.4826 * mads

    # Fallback if a feature has zero variation.
    scales[scales < 1e-9] = 1.0

    standardised_candidates = (
        candidate_matrix - medians
    ) / scales

    standardised_event = (
        event_vector - medians
    ) / scales

    distances = np.sqrt(
        np.sum(
            (standardised_candidates - standardised_event) ** 2,
            axis=1
        )
    )

    nearest_indices = np.argsort(distances)[:MATCH_COUNT]

    matched_candidates = []

    for candidate_index in nearest_indices:

        candidate = candidates[candidate_index]

        matched_candidates.append({
            "timestamp": candidate["timestamp"],
            "distance": distances[candidate_index]
        })

    # --------------------------------------------------------
    # FORWARD OUTCOMES
    # --------------------------------------------------------

    for horizon in HORIZONS:

        event_outcomes = calculate_forward_metrics(
            timestamp,
            direction,
            horizon
        )

        if event_outcomes is None:
            continue

        control_outcomes = []

        for candidate in matched_candidates:

            metrics = calculate_forward_metrics(
                candidate["timestamp"],
                direction,
                horizon
            )

            if metrics is not None:
                control_outcomes.append(metrics)

        if len(control_outcomes) < 10:
            continue

        result = {
            "date": event_date,
            "second_time": timestamp,
            "direction": direction,
            "sequence_type": sequence_type,
            "horizon": horizon,
            "matched_controls": len(control_outcomes),
            "mean_match_distance": np.mean(
                [candidate["distance"] for candidate in matched_candidates]
            )
        }
        for feature in feature_names:

            result[f"event_{feature}"] = event_features[feature]

            control_feature_values = [
                candidate["features"][feature]
                for candidate in candidates
                if candidate["timestamp"] in [
                    matched["timestamp"]
                    for matched in matched_candidates
                ]
            ]

            result[f"control_{feature}"] = np.mean(
                control_feature_values
            )
        

        for metric in outcome_names:

            event_value = event_outcomes[metric]

            control_value = np.mean([
                control[metric]
                for control in control_outcomes
            ])

            result[f"sequence_{metric}"] = event_value
            result[f"control_{metric}"] = control_value

            result[f"difference_{metric}"] = (
                event_value - control_value
            )

        results.append(result)

    if (index + 1) % 50 == 0:
        print(f"Processed {index + 1} events.")

results = pd.DataFrame(results)

if results.empty:
    raise ValueError("No matched observations were generated.")

results.to_csv(
    "data/volatility_conditioned_event_results.csv",
    index=False
)

print("\nMatched event-horizon observations:", len(results))

# ============================================================
# SUMMARY RESULTS
# ============================================================

print("\nVOLATILITY-CONDITIONED CONTROL RESULTS")
print("--------------------------------------")

summary_rows = []

for horizon in HORIZONS:

    subset = results[
        results["horizon"] == horizon
    ]

    for metric in outcome_names:

        summary_rows.append({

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

summary = pd.DataFrame(summary_rows)

print(summary.round(4).to_string(index=False))

summary.to_csv(
    "data/volatility_conditioned_summary.csv",
    index=False
)

# ============================================================
# MATCH QUALITY AUDIT
# ============================================================


print("\nMATCH QUALITY AUDIT")
print("-------------------")

print(
    results.groupby("horizon").agg(
        observations=("date", "size"),
        dates=("date", "nunique"),
        average_controls=("matched_controls", "mean"),
        median_match_distance=("mean_match_distance", "median"),
        average_event_pre_volatility=(
            "event_pre_realised_volatility", "mean"
        ),
        average_control_pre_volatility=(
            "control_pre_realised_volatility", "mean"
        ),
        average_event_pre_range=("event_pre_range", "mean"),
        average_control_pre_range=("control_pre_range", "mean")
    ).round(4).to_string()
)

# ============================================================
# DATE-LEVEL MOVING-BLOCK BOOTSTRAP
# ============================================================

print("\nDATE-LEVEL MOVING-BLOCK BOOTSTRAP")
print("---------------------------------")

available_dates = dates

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

for horizon in HORIZONS:

    subset = results[
        results["horizon"] == horizon
    ]

    for metric in outcome_names:

        daily = subset.groupby("date")[
            f"difference_{metric}"
        ].mean()

        panel = np.array([
            daily.get(date, np.nan)
            for date in available_dates
        ], dtype=float)

        lower, upper, p_value = moving_block_bootstrap(panel)

        bootstrap_rows.append({

            "horizon": horizon,
            "metric": metric,
            "dates": int(np.isfinite(panel).sum()),

            "mean_difference": np.nanmean(panel),

            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value
        })

bootstrap_results = pd.DataFrame(bootstrap_rows)

print(
    bootstrap_results.round(4).to_string(index=False)
)

bootstrap_results.to_csv(
    "data/volatility_conditioned_bootstrap.csv",
    index=False
)

# ============================================================
# FINISH
# ============================================================

print("\nSaved files:")
print("data/volatility_conditioned_event_results.csv")
print("data/volatility_conditioned_summary.csv")
print("data/volatility_conditioned_bootstrap.csv")

print("\nAnalysis complete.")
