import pandas as pd
import numpy as np

predictions = pd.read_csv(
    "data/sequence_forecasting_predictions.csv"
)

predictions["date"] = predictions["date"].astype(str)

models = {
    "baseline": (
        "baseline_squared_error",
        "baseline_absolute_error"
    ),
    "enhanced": (
        "enhanced_squared_error",
        "enhanced_absolute_error"
    )
}

print("\nFORECASTING ERROR DIAGNOSTICS")
print("=============================")

# ------------------------------------------------------------
# 1. PERFORMANCE BY YEAR AND HORIZON
# ------------------------------------------------------------

print("\nOVERALL PERFORMANCE")

for year in sorted(predictions["year"].unique()):

    for horizon in [5, 10, 15, 20]:

        subset = predictions[
            (predictions["year"] == year)
            & (predictions["horizon"] == horizon)
        ]

        if subset.empty:
            continue

        print(f"\nYear {year}, horizon {horizon}m")

        for model, (sq_col, abs_col) in models.items():

            mae = subset[abs_col].mean()
            rmse = np.sqrt(subset[sq_col].mean())

            print(
                f"{model:10s} | "
                f"MAE: {mae:10.3f} | "
                f"RMSE: {rmse:10.3f}"
            )

# ------------------------------------------------------------
# 2. DATES CONTRIBUTING MOST TO SQUARED ERROR
# ------------------------------------------------------------

print("\nTOP 10 DATES BY SQUARED ERROR")
print("=============================")

for year in sorted(predictions["year"].unique()):

    for horizon in [5, 10, 15, 20]:

        subset = predictions[
            (predictions["year"] == year)
            & (predictions["horizon"] == horizon)
        ]

        if subset.empty:
            continue

        for model, (sq_col, abs_col) in models.items():

            daily = (
                subset.groupby("date")
                .agg(
                    squared_error=(sq_col, "sum"),
                    observations=(sq_col, "count"),
                    mean_absolute_error=(abs_col, "mean")
                )
                .reset_index()
            )

            total_squared_error = daily["squared_error"].sum()

            daily["squared_error_share_pct"] = (
                100 * daily["squared_error"]
                / total_squared_error
            )

            print(
                f"\nYear {year} | "
                f"{horizon}m | {model.upper()}"
            )

            print(
                daily.nlargest(10, "squared_error")
                .round(3)
                .to_string(index=False)
            )

# ------------------------------------------------------------
# 3. SENSITIVITY: REMOVE TOP 1 AND TOP 5 ERROR DATES
# ------------------------------------------------------------

print("\nDATE-CONCENTRATION SENSITIVITY")
print("==============================")

for year in sorted(predictions["year"].unique()):

    for horizon in [5, 10, 15, 20]:

        subset = predictions[
            (predictions["year"] == year)
            & (predictions["horizon"] == horizon)
        ].copy()

        if subset.empty:
            continue

        for model, (sq_col, abs_col) in models.items():

            daily_error = (
                subset.groupby("date")[sq_col]
                .sum()
                .sort_values(ascending=False)
            )

            top_1_date = daily_error.index[0]
            top_5_dates = daily_error.head(5).index.tolist()

            original_rmse = np.sqrt(subset[sq_col].mean())

            without_top_1 = subset[
                subset["date"] != top_1_date
            ]

            without_top_5 = subset[
                ~subset["date"].isin(top_5_dates)
            ]

            rmse_without_top_1 = np.sqrt(
                without_top_1[sq_col].mean()
            )

            rmse_without_top_5 = np.sqrt(
                without_top_5[sq_col].mean()
            )

            print(
                f"\nYear {year} | "
                f"{horizon}m | {model.upper()}"
            )

            print(f"Original RMSE:       {original_rmse:.3f}")
            print(f"Largest error date:  {top_1_date}")
            print(f"RMSE without date:   {rmse_without_top_1:.3f}")
            print(f"RMSE without top 5:  {rmse_without_top_5:.3f}")

# ------------------------------------------------------------
# 4. SPECIFIC INSPECTION: 7 APRIL 2025
# ------------------------------------------------------------

print("\n7 APRIL 2025 INSPECTION")
print("=======================")

april_7 = predictions[
    predictions["date"].str[:10] == "2025-04-07"
].copy()

if april_7.empty:

    print("No 7 April 2025 observations found.")

else:

    for horizon in [5, 10, 15, 20]:

        subset = april_7[
            april_7["horizon"] == horizon
        ]

        if subset.empty:
            continue

        print(f"\nHorizon: {horizon}m")

        for model, (sq_col, abs_col) in models.items():

            print(
                f"{model.upper()} | "
                f"Observations: {len(subset)} | "
                f"MAE: {subset[abs_col].mean():.3f} | "
                f"RMSE: {np.sqrt(subset[sq_col].mean()):.3f} | "
                f"Squared error contribution: "
                f"{subset[sq_col].sum():.3f}"
            )

        print(
            subset[
                [
                    "timestamp",
                    "sequence_completed",
                    "actual_volatility",
                    "baseline_prediction",
                    "enhanced_prediction",
                    "baseline_absolute_error",
                    "enhanced_absolute_error"
                ]
            ].to_string(index=False)
        )

# ------------------------------------------------------------
# 5. EXTREME INDIVIDUAL FORECAST ERRORS
# ------------------------------------------------------------

print("\nLARGEST INDIVIDUAL FORECAST ERRORS")
print("==================================")

for year in [2025, 2026]:

    subset = predictions[
        predictions["year"] == year
    ]

    for model, (sq_col, abs_col) in models.items():

        print(f"\nYear {year} | {model.upper()}")

        print(
            subset.nlargest(10, sq_col)[
                [
                    "timestamp",
                    "horizon",
                    "sequence_completed",
                    "actual_volatility",
                    "baseline_prediction",
                    "enhanced_prediction",
                    abs_col
                ]
            ].to_string(index=False)
        )

print("\nDiagnostics complete.")