
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

HORIZONS = [5, 10, 15, 20]

BASE_FEATURES = [
    "pre_realised_volatility_5",
    "pre_realised_volatility_20",
    "pre_range_20",
    "pre_total_movement_20"
]

ENHANCED_FEATURES = BASE_FEATURES + [
    "sequence_completed"
]

TEST_YEARS = [2025, 2026]

RIDGE_ALPHA = 10.0

# ============================================================
# LOAD DATA
# ============================================================

print("Loading data...")

bars = pd.read_csv("data/NQ_1min_research.csv")
sequences = pd.read_csv("data/sweep_sequence_details.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
bars["session_date"] = bars["session_date"].astype(str)

print("Bars:", len(bars))
print("Sequence records:", len(sequences))

# ============================================================
# PARSE SEQUENCE EVENT TIMESTAMPS
# ============================================================

sequence_timestamps = set()

for row in sequences.itertuples(index=False):

    event_date = str(row.date)[:10]
    second_time = str(row.second_time)

    parsed = pd.to_datetime(
        second_time,
        errors="coerce"
    )

    # Handle time-only values such as 10:07 or 10:07:00.
    if pd.isna(parsed) or parsed.year == 1900:

        parsed = pd.to_datetime(
            f"{event_date} {second_time}",
            errors="coerce"
        )

    if pd.isna(parsed):
        continue

    sequence_timestamps.add(
        parsed.floor("min")
    )

print(
    "Unique sequence completion timestamps:",
    len(sequence_timestamps)
)

# ============================================================
# BUILD BAR LOOKUP
# ============================================================

print("\nBuilding timestamp lookup...")

bar_lookup = {}

for row in bars.itertuples(index=False):

    bar_lookup[row.datetime_et] = {
        "close": float(row.close),
        "high": float(row.high),
        "low": float(row.low),
        "segment_id": row.segment_id,
        "session_date": row.session_date
    }

# ============================================================
# FEATURE AND TARGET CONSTRUCTION
# ============================================================

def build_observation(timestamp, horizon):

    current = bar_lookup.get(timestamp)

    if current is None:
        return None

    session_date = current["session_date"]
    segment_id = current["segment_id"]

    # --------------------------------------------------------
    # Previous 20 completed bars, excluding current bar.
    # --------------------------------------------------------

    previous = []

    for offset in range(-20, 0):

        t = timestamp + pd.Timedelta(minutes=offset)
        bar = bar_lookup.get(t)

        if bar is None:
            return None

        if bar["session_date"] != session_date:
            return None

        if bar["segment_id"] != segment_id:
            return None

        previous.append(bar)

    previous_closes = np.array(
        [bar["close"] for bar in previous],
        dtype=float
    )

    previous_changes = np.diff(previous_closes)

    # Five-minute volatility: five close-to-close returns.
    last_six_closes = previous_closes[-6:]

    changes_5 = np.diff(last_six_closes)

    pre_rv_5 = np.sqrt(
        np.sum(changes_5 ** 2)
    )

    pre_rv_20 = np.sqrt(
        np.sum(previous_changes ** 2)
    )

    pre_range_20 = (
        max(bar["high"] for bar in previous)
        - min(bar["low"] for bar in previous)
    )

    pre_total_movement_20 = np.sum(
        np.abs(previous_changes)
    )

    # --------------------------------------------------------
    # Future realised volatility.
    # Forecast starts after the current bar has closed.
    # --------------------------------------------------------

    future_closes = [current["close"]]

    for offset in range(1, horizon + 1):

        t = timestamp + pd.Timedelta(minutes=offset)
        bar = bar_lookup.get(t)

        if bar is None:
            return None

        if bar["session_date"] != session_date:
            return None

        if bar["segment_id"] != segment_id:
            return None

        future_closes.append(bar["close"])

    future_changes = np.diff(
        np.array(future_closes, dtype=float)
    )

    target_volatility = np.sqrt(
        np.sum(future_changes ** 2)
    )

    return {
        "pre_realised_volatility_5": pre_rv_5,
        "pre_realised_volatility_20": pre_rv_20,
        "pre_range_20": pre_range_20,
        "pre_total_movement_20": pre_total_movement_20,
        "target_realised_volatility": target_volatility
    }

# ============================================================
# BUILD DATASET
# ============================================================

print("\nBuilding forecasting dataset...")

candidate_bars = bars[
    bars["datetime_et"].dt.strftime("%H:%M").between(
        "09:55", "10:20"
    )
].copy()

candidate_bars = candidate_bars.sort_values(
    "datetime_et"
)

dataset_rows = []

for row in candidate_bars.itertuples(index=False):

    timestamp = row.datetime_et

    sequence_flag = int(
        timestamp in sequence_timestamps
    )

    for horizon in HORIZONS:

        observation = build_observation(
            timestamp,
            horizon
        )

        if observation is None:
            continue

        dataset_rows.append({

            "timestamp": timestamp,
            "date": row.session_date,
            "year": timestamp.year,
            "horizon": horizon,

            "sequence_completed": sequence_flag,

            **observation
        })

dataset = pd.DataFrame(dataset_rows)

if dataset.empty:
    raise ValueError(
        "No forecasting observations were generated."
    )

dataset.to_csv(
    "data/sequence_forecasting_dataset.csv",
    index=False
)

print("Forecasting observations:", len(dataset))
print(
    "Unique forecast timestamps:",
    dataset["timestamp"].nunique()
)

print(
    "Sequence observations:",
    dataset.drop_duplicates(
        subset=["timestamp"]
    )["sequence_completed"].sum()
)

print(
    "Years:",
    sorted(dataset["year"].unique())
)

# ============================================================
# RIDGE REGRESSION
# ============================================================

def fit_ridge(X, y, alpha):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    means = X.mean(axis=0)
    scales = X.std(axis=0)

    scales[scales < 1e-10] = 1.0

    X_scaled = (X - means) / scales

    # Standardise target in log-volatility space.
    y_mean = y.mean()
    y_std = y.std()

    if y_std < 1e-10:
        y_std = 1.0

    y_scaled = (y - y_mean) / y_std

    # Intercept is handled separately and not penalised.
    X_design = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    penalty = np.eye(X_design.shape[1]) * alpha
    penalty[0, 0] = 0.0

    coefficients = np.linalg.solve(
        X_design.T @ X_design + penalty,
        X_design.T @ y_scaled
    )

    return {
        "means": means,
        "scales": scales,
        "y_mean": y_mean,
        "y_std": y_std,
        "coefficients": coefficients
    }


def predict_ridge(model, X):

    X = np.asarray(X, dtype=float)

    X_scaled = (
        X - model["means"]
    ) / model["scales"]

    X_design = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    prediction_scaled = (
        X_design @ model["coefficients"]
    )

    prediction_log = (
        prediction_scaled * model["y_std"]
        + model["y_mean"]
    )

    # Convert predictions back from log1p space.
    prediction = np.expm1(prediction_log)

    return np.maximum(prediction, 0.0)


# ============================================================
# EVALUATION METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return mae, rmse


# ============================================================
# CHRONOLOGICAL OUT-OF-SAMPLE TESTING
# ============================================================

print("\nOUT-OF-SAMPLE FORECAST RESULTS")
print("==============================")

forecast_results = []
prediction_rows = []

for test_year in TEST_YEARS:

    train_years = [
        year for year in sorted(dataset["year"].unique())
        if year < test_year
    ]

    if not train_years:
        continue

    print(f"\nTraining years: {train_years}")
    print(f"Testing year: {test_year}")

    for horizon in HORIZONS:

        train = dataset[
            (dataset["year"].isin(train_years))
            & (dataset["horizon"] == horizon)
        ].copy()

        test = dataset[
            (dataset["year"] == test_year)
            & (dataset["horizon"] == horizon)
        ].copy()

        if len(train) < 100 or len(test) < 100:
            print(
                f"Skipping {test_year}, {horizon}m: "
                "insufficient observations."
            )
            continue

        train_event_count = int(
            train["sequence_completed"].sum()
        )

        test_event_count = int(
            test["sequence_completed"].sum()
        )

        if train_event_count < 10:
            print(
                f"Skipping {test_year}, {horizon}m: "
                "too few training events."
            )
            continue

        # Log-transform volatility target.
        y_train = np.log1p(
            train["target_realised_volatility"].to_numpy()
        )

        y_test = test[
            "target_realised_volatility"
        ].to_numpy()

        # ----------------------------------------------------
        # BASELINE MODEL
        # ----------------------------------------------------

        baseline = fit_ridge(
            train[BASE_FEATURES].to_numpy(),
            y_train,
            RIDGE_ALPHA
        )

        baseline_prediction = predict_ridge(
            baseline,
            test[BASE_FEATURES].to_numpy()
        )

        # ----------------------------------------------------
        # SEQUENCE-ENHANCED MODEL
        # ----------------------------------------------------

        enhanced = fit_ridge(
            train[ENHANCED_FEATURES].to_numpy(),
            y_train,
            RIDGE_ALPHA
        )

        enhanced_prediction = predict_ridge(
            enhanced,
            test[ENHANCED_FEATURES].to_numpy()
        )
        # ----------------------------------------------------
        # SAVE INDIVIDUAL OUT-OF-SAMPLE PREDICTIONS
        # ----------------------------------------------------

        for i, (_, row) in enumerate(test.iterrows()):

            actual = float(y_test[i])
            baseline_pred = float(baseline_prediction[i])
            enhanced_pred = float(enhanced_prediction[i])

            prediction_rows.append({

                "timestamp": row["timestamp"],
                "date": row["date"],
                "year": int(row["year"]),
                "horizon": int(row["horizon"]),
                "sequence_completed": int(
                    row["sequence_completed"]
                ),

                "actual_volatility": actual,

                "baseline_prediction": baseline_pred,
                "enhanced_prediction": enhanced_pred,

                "baseline_absolute_error": abs(
                    actual - baseline_pred
                ),

                "enhanced_absolute_error": abs(
                    actual - enhanced_pred
                ),

                "baseline_squared_error": (
                    actual - baseline_pred
                ) ** 2,

                "enhanced_squared_error": (
                    actual - enhanced_pred
                ) ** 2
            })


        # ----------------------------------------------------
        # ALL TEST OBSERVATIONS
        # ----------------------------------------------------

        baseline_mae, baseline_rmse = calculate_metrics(
            y_test,
            baseline_prediction
        )

        enhanced_mae, enhanced_rmse = calculate_metrics(
            y_test,
            enhanced_prediction
        )

        mae_improvement = (
            100 * (baseline_mae - enhanced_mae)
            / baseline_mae
        )

        rmse_improvement = (
            100 * (baseline_rmse - enhanced_rmse)
            / baseline_rmse
        )

        # ----------------------------------------------------
        # SEQUENCE EVENTS ONLY
        # ----------------------------------------------------

        event_mask = (
            test["sequence_completed"].to_numpy() == 1
        )

        event_count = int(event_mask.sum())

        if event_count > 0:

            event_baseline_mae, event_baseline_rmse = (
                calculate_metrics(
                    y_test[event_mask],
                    baseline_prediction[event_mask]
                )
            )

            event_enhanced_mae, event_enhanced_rmse = (
                calculate_metrics(
                    y_test[event_mask],
                    enhanced_prediction[event_mask]
                )
            )

        else:

            event_baseline_mae = np.nan
            event_baseline_rmse = np.nan
            event_enhanced_mae = np.nan
            event_enhanced_rmse = np.nan

        # ----------------------------------------------------
        # STORE RESULTS
        # ----------------------------------------------------

        forecast_results.append({

            "test_year": test_year,
            "training_years": ",".join(
                str(year) for year in train_years
            ),
            "horizon": horizon,

            "training_observations": len(train),
            "test_observations": len(test),

            "training_sequence_events": train_event_count,
            "test_sequence_events": test_event_count,

            "baseline_mae": baseline_mae,
            "enhanced_mae": enhanced_mae,
            "mae_improvement_pct": mae_improvement,

            "baseline_rmse": baseline_rmse,
            "enhanced_rmse": enhanced_rmse,
            "rmse_improvement_pct": rmse_improvement,

            "event_baseline_mae": event_baseline_mae,
            "event_enhanced_mae": event_enhanced_mae,

            "event_baseline_rmse": event_baseline_rmse,
            "event_enhanced_rmse": event_enhanced_rmse
        })

        print(
            f"{horizon:2d}m | "
            f"Train: {len(train):5d} | "
            f"Test: {len(test):5d} | "
            f"Test events: {event_count:3d} | "
            f"MAE improvement: {mae_improvement:7.2f}% | "
            f"RMSE improvement: {rmse_improvement:7.2f}%"
        )

# ============================================================
# SAVE RESULTS
# ============================================================



results = pd.DataFrame(forecast_results)

if results.empty:
    raise ValueError(
        "No forecasting results were produced. "
        "Check the year splits and event counts."
    )

results.to_csv(
    "data/sequence_forecasting_results.csv",
    index=False
)

predictions = pd.DataFrame(prediction_rows)

predictions.to_csv(
    "data/sequence_forecasting_predictions.csv",
    index=False
)

print(
    "Individual predictions saved:",
    len(predictions)
)


print("\nDETAILED FORECAST RESULTS")
print("=========================")

print(
    results.round(4).to_string(index=False)
)

print("\nFILES SAVED")
print("data/sequence_forecasting_predictions.csv")
print("===========")

print("data/sequence_forecasting_dataset.csv")
print("data/sequence_forecasting_results.csv")

print("\nForecasting experiment complete.")
