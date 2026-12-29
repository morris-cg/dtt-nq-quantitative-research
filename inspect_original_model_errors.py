
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# LOAD PREDICTIONS
# --------------------------------------------------

file_path = Path("data/target_transformation_predictions.csv")

df = pd.read_csv(file_path)

df["date"] = pd.to_datetime(df["date"]).dt.date

# Keep only original-target predictions
df = df[df["target_transform"] == "original"].copy()

# Actual minus predicted:
# Positive = model underpredicted volatility
# Negative = model overpredicted volatility

df["error"] = df["actual"] - df["predicted"]
df["absolute_error"] = df["error"].abs()
df["squared_error"] = df["error"] ** 2

print("ORIGINAL-TARGET MODEL ERROR AUDIT")
print("---------------------------------")
print(f"Observations: {len(df):,}")
print(f"Years: {sorted(df['test_year'].unique())}")
print(f"Horizons: {sorted(df['horizon'].unique())}")
print(f"Models: {sorted(df['model_type'].unique())}")


# --------------------------------------------------
# SUMMARY FUNCTION
# --------------------------------------------------

def calculate_metrics(group):

    actual = group["actual"]
    predicted = group["predicted"]
    error = group["error"]

    return {
        "observations": len(group),
        "actual_mean": actual.mean(),
        "predicted_mean": predicted.mean(),
        "mae": group["absolute_error"].mean(),
        "rmse": np.sqrt(group["squared_error"].mean()),
        "mean_error": error.mean(),
        "median_error": error.median(),
        "underprediction_pct": (error > 0).mean() * 100,
        "mean_prediction_ratio": (
            predicted.mean() / actual.mean()
            if actual.mean() != 0 else np.nan
        ),
        "max_actual": actual.max(),
        "max_predicted": predicted.max()
    }


# --------------------------------------------------
# 1. OVERALL TEST-PERIOD PERFORMANCE
# --------------------------------------------------

overall_rows = []

for (year, horizon, model), group in df.groupby(
    ["test_year", "horizon", "model_type"]
):

    row = {
        "test_year": year,
        "horizon": horizon,
        "model_type": model
    }

    row.update(calculate_metrics(group))
    overall_rows.append(row)

overall = pd.DataFrame(overall_rows)

print("\n\nOVERALL MODEL PERFORMANCE")
print("-------------------------")
print(overall.round(4).to_string(index=False))


# --------------------------------------------------
# 2. TOP 5% HIGHEST-ACTUAL-VOLATILITY OBSERVATIONS
# --------------------------------------------------

extreme_rows = []

for (year, horizon, model), group in df.groupby(
    ["test_year", "horizon", "model_type"]
):

    threshold = group["actual"].quantile(0.95)

    extreme = group[group["actual"] >= threshold].copy()

    row = {
        "test_year": year,
        "horizon": horizon,
        "model_type": model,
        "actual_95th_percentile": threshold
    }

    row.update(calculate_metrics(extreme))
    extreme_rows.append(row)

extreme_summary = pd.DataFrame(extreme_rows)

print("\n\nTOP 5% HIGHEST-VOLATILITY OBSERVATIONS")
print("--------------------------------------")
print(extreme_summary.round(4).to_string(index=False))


# --------------------------------------------------
# 3. 7 APRIL 2025 EXTREME SESSION
# --------------------------------------------------

april_7 = df[
    (df["date"] == pd.Timestamp("2025-04-07").date())
].copy()

print("\n\n7 APRIL 2025 EXTREME SESSION")
print("----------------------------")

if len(april_7) == 0:

    print("No observations found for 7 April 2025.")

else:

    april_rows = []

    for (horizon, model), group in april_7.groupby(
        ["horizon", "model_type"]
    ):

        row = {
            "horizon": horizon,
            "model_type": model
        }

        row.update(calculate_metrics(group))
        april_rows.append(row)

    april_summary = pd.DataFrame(april_rows)

    print(april_summary.round(4).to_string(index=False))


# --------------------------------------------------
# 4. WORST UNDERPREDICTIONS
# --------------------------------------------------

print("\n\nLARGEST UNDERPREDICTIONS")
print("------------------------")

worst = (
    df.sort_values("error", ascending=False)
    .groupby(["test_year", "horizon", "model_type"])
    .head(5)
    .sort_values(
        ["test_year", "horizon", "model_type", "error"],
        ascending=[True, True, True, False]
    )
)

display_columns = [
    "test_year",
    "date",
    "horizon",
    "model_type",
    "actual",
    "predicted",
    "error"
]

print(worst[display_columns].round(4).to_string(index=False))


# --------------------------------------------------
# 5. SAVE OUTPUTS
# --------------------------------------------------

overall.to_csv(
    "data/original_model_error_summary.csv",
    index=False
)

extreme_summary.to_csv(
    "data/original_model_extreme_summary.csv",
    index=False
)

if len(april_7) > 0:
    april_summary.to_csv(
        "data/april_7_2025_error_summary.csv",
        index=False
    )

worst[display_columns].to_csv(
    "data/original_model_worst_predictions.csv",
    index=False
)

print("\n\nSaved diagnostic files:")
print("- data/original_model_error_summary.csv")
print("- data/original_model_extreme_summary.csv")
print("- data/april_7_2025_error_summary.csv")
print("- data/original_model_worst_predictions.csv")

print("\nAudit complete.")
