
import pandas as pd
import numpy as np

df = pd.read_csv("data/all_cross_date_control_outcomes.csv")

print("SWEEP CONSISTENCY ANALYSIS")
print("--------------------------")

for direction in ["bearish", "bullish"]:

    for horizon in [5, 10, 15, 20]:

        sample = df[
            (df["direction"] == direction) &
            (df["horizon"] == horizon)
        ].copy()

        values = sample["difference"]

        print(f"\n{direction.upper()} — {horizon} MINUTES")
        print("--------------------------------")

        print(f"Observations: {len(values)}")

        print(f"Mean: {values.mean():.3f}")
        print(f"Median: {values.median():.3f}")
        print(f"Standard deviation: {values.std():.3f}")

        print(f"10th percentile: {values.quantile(0.10):.3f}")
        print(f"25th percentile: {values.quantile(0.25):.3f}")
        print(f"75th percentile: {values.quantile(0.75):.3f}")
        print(f"90th percentile: {values.quantile(0.90):.3f}")

        print(
            f"Positive observations: "
            f"{(values > 0).mean() * 100:.2f}%"
        )

        print(
            f"Top 5% contribution to positive returns: "
            f"{values[values > 0].nlargest(
                max(1, int(len(values) * 0.05))
            ).sum() / values.clip(lower=0).sum() * 100:.2f}%"
        )

print("\nAnalysis complete.")
