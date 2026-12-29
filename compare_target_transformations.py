
import pandas as pd
import numpy as np

# ============================================================
# SETTINGS
# ============================================================

HORIZONS = [5, 10, 15, 20]
TEST_YEARS = [2025, 2026]
RIDGE_ALPHA = 10.0

BASE_FEATURES = [
    "pre_realised_volatility_5",
    "pre_realised_volatility_20",
    "pre_range_20",
    "pre_total_movement_20"
]

ENHANCED_FEATURES = BASE_FEATURES + [
    "sequence_completed"
]

EXTREME_DATE = "2025-04-07"

# ============================================================
# LOAD EXISTING FORECASTING DATASET
# ============================================================

print("Loading forecasting dataset...")

dataset = pd.read_csv(
    "data/sequence_forecasting_dataset.csv"
)

dataset["date"] = dataset["date"].astype(str)

print("Observations:", len(dataset))
print("Years:", sorted(dataset["year"].unique()))

# ============================================================
# RIDGE REGRESSION
# ============================================================

def fit_ridge(X, y, alpha, log_target):

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    if log_target:
        y = np.log1p(y)

    x_mean = X.mean(axis=0)
    x_std = X.std(axis=0)
    x_std[x_std < 1e-10] = 1.0

    X_scaled = (X - x_mean) / x_std

    y_mean = y.mean()
    y_std = y.std()

    if y_std < 1e-10:
        y_std = 1.0

    y_scaled = (y - y_mean) / y_std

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
        "x_mean": x_mean,
        "x_std": x_std,
        "y_mean": y_mean,
        "y_std": y_std,
        "coefficients": coefficients,
        "log_target": log_target
    }


def predict_ridge(model, X):

    X = np.asarray(X, dtype=float)

    X_scaled = (
        X - model["x_mean"]
    ) / model["x_std"]

    X_design = np.column_stack([
        np.ones(len(X_scaled)),
        X_scaled
    ])

    prediction_scaled = (
        X_design @ model["coefficients"]
    )

    prediction_transformed = (
        prediction_scaled * model["y_std"]
        + model["y_mean"]
    )

    if model["log_target"]:
        prediction = np.expm1(prediction_transformed)
    else:
        prediction = prediction_transformed

    # Volatility cannot be negative.
    return np.maximum(prediction, 0.0)


# ============================================================
# METRICS
# ============================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    errors = actual - predicted

    return {
        "mae": np.mean(np.abs(errors)),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "median_absolute_error": np.median(np.abs(errors)),
        "maximum_prediction": np.max(predicted)
    }


# ============================================================
# OUT-OF-SAMPLE COMPARISON
# ============================================================

results = []
prediction_rows = []

for test_year in TEST_YEARS:

    train_years = [
        year for year in sorted(dataset["year"].unique())
        if year < test_year
    ]

    print("\n========================================")
    print("TEST YEAR:", test_year)
    print("TRAINING YEARS:", train_years)
    print("========================================")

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
            continue

        y_train = train[
            "target_realised_volatility"
        ].to_numpy()

        y_test = test[
            "target_realised_volatility"
        ].to_numpy()

        configurations = [
            ("baseline", BASE_FEATURES),
            ("enhanced", ENHANCED_FEATURES)
        ]

        for model_type, features in configurations:

            for target_transform in ["log", "original"]:

                log_target = target_transform == "log"

                model = fit_ridge(
                    train[features].to_numpy(),
                    y_train,
                    RIDGE_ALPHA,
                    log_target
                )

                predictions = predict_ridge(
                    model,
                    test[features].to_numpy()
                )

                # Save predictions for later inspection.
                for i, (_, row) in enumerate(test.iterrows()):

                    prediction_rows.append({
                        "test_year": test_year,
                        "horizon": horizon,
                        "model_type": model_type,
                        "target_transform": target_transform,
                        "timestamp": row["timestamp"],
                        "date": row["date"],
                        "sequence_completed": row["sequence_completed"],
                        "actual": y_test[i],
                        "predicted": predictions[i]
                    })

                # Evaluate full test year.
                subsets = {
                    "all": np.ones(len(test), dtype=bool)
                }

                if test_year == 2025:

                    dates = test["date"].to_numpy()

                    subsets["april_7_only"] = (
                        dates == EXTREME_DATE
                    )

                    subsets["excluding_april_7"] = (
                        dates != EXTREME_DATE
                    )

                for subset_name, mask in subsets.items():

                    if mask.sum() == 0:
                        continue

                    metrics = calculate_metrics(
                        y_test[mask],
                        predictions[mask]
                    )

                    results.append({
                        "test_year": test_year,
                        "horizon": horizon,
                        "model_type": model_type,
                        "target_transform": target_transform,
                        "subset": subset_name,
                        "observations": int(mask.sum()),
                        **metrics
                    })

                    print(
                        f"{test_year} | {horizon:2d}m | "
                        f"{model_type:8s} | "
                        f"{target_transform:8s} | "
                        f"{subset_name:18s} | "
                        f"MAE: {metrics['mae']:10.3f} | "
                        f"RMSE: {metrics['rmse']:10.3f} | "
                        f"Max prediction: "
                        f"{metrics['maximum_prediction']:12.3f}"
                    )


# ============================================================
# SAVE RESULTS
# ============================================================

results_df = pd.DataFrame(results)

predictions_df = pd.DataFrame(prediction_rows)

results_df.to_csv(
    "data/target_transformation_comparison.csv",
    index=False
)

predictions_df.to_csv(
    "data/target_transformation_predictions.csv",
    index=False
)

print("\n========================================")
print("COMPARISON SUMMARY")
print("========================================")

print(
    results_df.round(4).to_string(index=False)
)

print("\nFILES SAVED:")
print("data/target_transformation_comparison.csv")
print("data/target_transformation_predictions.csv")

print("\nComparison complete.")
