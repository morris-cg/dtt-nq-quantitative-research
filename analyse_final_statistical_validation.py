
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS — FIXED BEFORE RUNNING
# ============================================================

HORIZONS = [5, 10, 15, 20]

FEATURES = [
    "pre_realised_volatility",
    "pre_range",
    "pre_total_movement",
    "pre_absolute_net_return"
]

METRICS = [
    "realised_volatility",
    "absolute_return",
    "directional_return",
    "directional_efficiency"
]

MATCH_COUNT = 20
MINIMUM_CANDIDATES = 30

# Maximum standardised Euclidean distance.
# This is a matching-quality threshold, not an outcome optimiser.
MAX_MATCH_DISTANCE = 3.0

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

trading_dates = sorted(bars["session_date"].unique())
date_positions = {
    date: i for i, date in enumerate(trading_dates)
}

print("One-minute bars:", len(bars))
print("Trading dates:", len(trading_dates))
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
# IDENTIFY ALL SWEEP TIMES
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
# PRE-EVENT FEATURES
# Uses only the 20 completed bars BEFORE the timestamp.
# ============================================================

def calculate_pre_features(timestamp):

    window = []

    for offset in range(-20, 0):

        t = timestamp + pd.Timedelta(minutes=offset)
        bar = bar_lookup.get(t)

        if bar is None:
            return None

        window.append(bar)

    if len({
        bar["segment_id"] for bar in window
    }) != 1:
        return None

    if len({
        bar["session_date"] for bar in window
    }) != 1:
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
# FORWARD OUTCOMES
# Entry is the event/control candle close.
# Forward window starts at the next minute.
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

    changes = np.diff(closes)
    net_return = closes[-1] - entry_price

    total_movement = np.sum(np.abs(changes))

    efficiency = (
        abs(net_return) / total_movement
        if total_movement > 0
        else 0.0
    )

    direction_sign = (
        1 if direction == "bullish" else -1
    )

    return {
        "realised_volatility": np.sqrt(
            np.sum(changes ** 2)
        ),

        "absolute_return": abs(net_return),

        "directional_return": (
            direction_sign * net_return
        ),

        "directional_efficiency": efficiency
    }

# ============================================================
# CONTROL ELIGIBILITY
# Exclude a control if a sweep occurs at its timestamp
# or during its next 20 minutes.
# ============================================================

def has_future_sweep(timestamp):

    for offset in range(0, 21):

        t = timestamp + pd.Timedelta(minutes=offset)

        if t in sweep_timestamps:
            return True

    return False

# ============================================================
# BUILD HISTORICAL MATCHES
# ============================================================

print("\nBuilding strict historical matches...")

event_records = []

excluded = {
    "invalid_event_features": 0,
    "insufficient_candidates": 0,
    "too_few_within_caliper": 0,
    "invalid_event_outcomes": 0
}

for index, event in sequences.iterrows():

    event_date = event["date"]
    timestamp = event["second_time"]
    direction = event["second_direction"]

    if timestamp.strftime("%Y-%m-%d") != event_date:
        continue

    event_features = calculate_pre_features(timestamp)

    if event_features is None:
        excluded["invalid_event_features"] += 1
        continue

    # Only strictly earlier trading dates.
    previous_dates = trading_dates[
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
        excluded["insufficient_candidates"] += 1
        continue

    # --------------------------------------------------------
    # STANDARDISE USING HISTORICAL CANDIDATES ONLY
    # --------------------------------------------------------

    candidate_matrix = np.array([
        [candidate["features"][name] for name in FEATURES]
        for candidate in candidates
    ], dtype=float)

    event_vector = np.array([
        event_features[name] for name in FEATURES
    ], dtype=float)

    medians = np.median(candidate_matrix, axis=0)

    mads = np.median(
        np.abs(candidate_matrix - medians),
        axis=0
    )

    scales = 1.4826 * mads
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

    # Apply fixed caliper before selecting nearest controls.
    eligible_indices = np.where(
        distances <= MAX_MATCH_DISTANCE
    )[0]

    if len(eligible_indices) < MATCH_COUNT:
        excluded["too_few_within_caliper"] += 1
        continue

    nearest_indices = eligible_indices[
        np.argsort(distances[eligible_indices])[:MATCH_COUNT]
    ]

    matched_controls = [
        candidates[i] for i in nearest_indices
    ]

    matched_distances = distances[nearest_indices]

    # --------------------------------------------------------
    # EVENT AND CONTROL OUTCOMES
    # --------------------------------------------------------

    event_outcomes_by_horizon = {}
    control_outcomes_by_horizon = {}

    valid_event = True

    for horizon in HORIZONS:

        event_outcome = calculate_forward_metrics(
            timestamp,
            direction,
            horizon
        )

        if event_outcome is None:
            valid_event = False
            break

        control_outcomes = []

        for control in matched_controls:

            outcome = calculate_forward_metrics(
                control["timestamp"],
                direction,
                horizon
            )

            if outcome is not None:
                control_outcomes.append(outcome)

        if len(control_outcomes) < MATCH_COUNT:
            valid_event = False
            break

        event_outcomes_by_horizon[horizon] = event_outcome
        control_outcomes_by_horizon[horizon] = control_outcomes

    if not valid_event:
        excluded["invalid_event_outcomes"] += 1
        continue

    event_records.append({

        "date": event_date,
        "timestamp": timestamp,
        "direction": direction,
        "sequence_type": event["sequence_type"],

        "event_features": event_features,

        "matched_controls": matched_controls,
        "matched_distances": matched_distances,

        "event_outcomes": event_outcomes_by_horizon,
        "control_outcomes": control_outcomes_by_horizon
    })

    if (index + 1) % 50 == 0:
        print(f"Processed {index + 1} events.")

print("\nMATCHING SUMMARY")
print("================")

print("Original sequence events:", len(sequences))
print("Successfully matched events:", len(event_records))

for reason, count in excluded.items():
    print(f"{reason}: {count}")

if len(event_records) < 30:
    raise ValueError(
        "Too few matched events for reliable validation."
    )

# ============================================================
# SAVE EVENT-LEVEL RESULTS
# ============================================================

result_rows = []

for record in event_records:

    for horizon in HORIZONS:

        row = {
            "date": record["date"],
            "timestamp": record["timestamp"],
            "direction": record["direction"],
            "sequence_type": record["sequence_type"],
            "horizon": horizon,
            "matched_controls": len(
                record["matched_controls"]
            ),
            "mean_match_distance": np.mean(
                record["matched_distances"]
            )
        }

        for feature in FEATURES:

            row[f"event_{feature}"] = (
                record["event_features"][feature]
            )

            control_feature_values = [
                control["features"][feature]
                for control in record["matched_controls"]
            ]

            row[f"control_{feature}"] = np.mean(
                control_feature_values
            )

        for metric in METRICS:

            event_value = (
                record["event_outcomes"][horizon][metric]
            )

            control_values = [
                control[metric]
                for control in record[
                    "control_outcomes"
                ][horizon]
            ]

            row[f"event_{metric}"] = event_value

            row[f"control_{metric}"] = np.mean(
                control_values
            )

            row[f"difference_{metric}"] = (
                event_value - np.mean(control_values)
            )

        result_rows.append(row)

results = pd.DataFrame(result_rows)

results.to_csv(
    "data/final_statistical_validation_events.csv",
    index=False
)

# ============================================================
# MATCHING BALANCE
# ============================================================

print("\nMATCHING BALANCE AUDIT")
print("======================")

unique_events = results.drop_duplicates(
    subset=["date", "timestamp"]
)

balance_rows = []

for feature in FEATURES:

    event_values = unique_events[
        f"event_{feature}"
    ].to_numpy()

    control_values = unique_events[
        f"control_{feature}"
    ].to_numpy()

    event_mean = np.mean(event_values)
    control_mean = np.mean(control_values)

    event_sd = np.std(event_values, ddof=1)
    control_sd = np.std(control_values, ddof=1)

    pooled_sd = np.sqrt(
        (event_sd ** 2 + control_sd ** 2) / 2
    )

    smd = (
        (event_mean - control_mean) / pooled_sd
        if pooled_sd > 0
        else np.nan
    )

    balance_rows.append({

        "feature": feature,
        "event_mean": event_mean,
        "control_mean": control_mean,
        "standardised_mean_difference": smd,
        "absolute_smd": abs(smd)
    })

balance = pd.DataFrame(balance_rows)

print(balance.round(4).to_string(index=False))

balance.to_csv(
    "data/final_statistical_validation_balance.csv",
    index=False
)

# ============================================================
# SUMMARY DIFFERENCES
# ============================================================

print("\nSTRICT MATCHING RESULTS")
print("=======================")

summary_rows = []

for horizon in HORIZONS:

    subset = results[
        results["horizon"] == horizon
    ]

    for metric in METRICS:

        summary_rows.append({

            "horizon": horizon,
            "metric": metric,
            "events": subset["timestamp"].nunique(),

            "sequence_mean": subset[
                f"event_{metric}"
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
    "data/final_statistical_validation_summary.csv",
    index=False
)

# ============================================================
# CALENDAR-AWARE MOVING-BLOCK BOOTSTRAP
#
# 1. Resample actual consecutive trading-date blocks.
# 2. Keep events grouped by their trading date.
# 3. Resample the 20 matched controls within each event.
#
# This includes control-selection uncertainty conditional
# on the historical candidate pools.
# ============================================================

print("\nCALENDAR-AWARE MOVING-BLOCK BOOTSTRAP")
print("=====================================")

date_to_records = {}

for record in event_records:

    date_to_records.setdefault(
        record["date"], []
    ).append(record)

n_dates = len(trading_dates)

if n_dates < BLOCK_LENGTH:
    raise ValueError("Not enough trading dates for block bootstrap.")

bootstrap_rows = []

for horizon in HORIZONS:

    for metric in METRICS:

        observed_daily = {}

        for date, records in date_to_records.items():

            differences = []

            for record in records:

                event_value = (
                    record["event_outcomes"][horizon][metric]
                )

                controls = record[
                    "control_outcomes"
                ][horizon]

                control_values = np.array([
                    control[metric] for control in controls
                ])

                differences.append(
                    event_value - np.mean(control_values)
                )

            observed_daily[date] = np.mean(differences)

        observed = np.mean(
            list(observed_daily.values())
        )

        bootstrap_values = []
        null_values = []

        max_start = n_dates - BLOCK_LENGTH

        for iteration in range(BOOTSTRAP_ITERATIONS):

            sampled_dates = []

            while len(sampled_dates) < n_dates:

                start = rng.integers(
                    0, max_start + 1
                )

                sampled_dates.extend(
                    trading_dates[start:start + BLOCK_LENGTH]
                )

            sampled_dates = sampled_dates[:n_dates]

            sampled_differences = []

            for date in sampled_dates:

                records = date_to_records.get(date, [])

                if not records:
                    continue

                daily_differences = []

                for record in records:

                    event_value = (
                        record["event_outcomes"][horizon][metric]
                    )

                    controls = record[
                        "control_outcomes"
                    ][horizon]

                    control_values = np.array([
                        control[metric] for control in controls
                    ])

                    # Resample matched controls with replacement.
                    sampled_controls = rng.choice(
                        control_values,
                        size=len(control_values),
                        replace=True
                    )

                    daily_differences.append(
                        event_value - np.mean(sampled_controls)
                    )

                sampled_differences.append(
                    np.mean(daily_differences)
                )

            if sampled_differences:

                bootstrap_values.append(
                    np.mean(sampled_differences)
                )

                # Centre the bootstrap distribution under the null.
                null_values.append(
                    np.mean(sampled_differences) - observed
                )

        lower, upper = np.percentile(
            bootstrap_values,
            [2.5, 97.5]
        )

        p_value = (
            1 + np.sum(
                np.abs(null_values) >= abs(observed)
            )
        ) / (len(null_values) + 1)

        bootstrap_rows.append({

            "horizon": horizon,
            "metric": metric,
            "events": len(event_records),
            "dates": len(observed_daily),

            "mean_difference": observed,
            "ci_lower": lower,
            "ci_upper": upper,
            "p_value": p_value
        })

        print(
            f"{metric:25s} "
            f"{horizon:2d}m | "
            f"Difference: {observed:8.3f} | "
            f"95% CI: [{lower:8.3f}, {upper:8.3f}] | "
            f"p={p_value:.4f}"
        )

bootstrap = pd.DataFrame(bootstrap_rows)

bootstrap.to_csv(
    "data/final_statistical_validation_bootstrap.csv",
    index=False
)

# ============================================================
# FINISH
# ============================================================

print("\nSAVED FILES")
print("===========")

print("data/final_statistical_validation_events.csv")
print("data/final_statistical_validation_balance.csv")
print("data/final_statistical_validation_summary.csv")
print("data/final_statistical_validation_bootstrap.csv")

print("\nFinal statistical validation complete.")
