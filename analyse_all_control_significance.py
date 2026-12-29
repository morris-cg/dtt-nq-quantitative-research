
import pandas as pd
import numpy as np

df = pd.read_csv("data/all_cross_date_control_outcomes.csv")

rng = np.random.default_rng(42)
BOOTSTRAPS = 10000

print("ALL-CONTROL CLUSTERED SIGNIFICANCE")
print("----------------------------------")

for direction in ["bearish", "bullish"]:

    for horizon in [5, 10, 15, 20]:

        sample = df[
            (df["direction"] == direction) &
            (df["horizon"] == horizon)
        ].copy()

        # One average observation per trading date.
        daily = (
            sample.groupby("event_date")["difference"]
            .mean()
        )

        values = daily.to_numpy()
        n = len(values)

        bootstrap = np.empty(BOOTSTRAPS)

        for i in range(BOOTSTRAPS):

            indices = rng.integers(0, n, size=n)

            bootstrap[i] = values[indices].mean()

        ci = np.percentile(
            bootstrap,
            [2.5, 97.5]
        )

        print(f"\n{direction.upper()} — {horizon} MINUTES")
        print("--------------------------------")

        print(f"Event observations: {len(sample)}")
        print(f"Trading dates: {n}")

        print(
            f"Mean difference: "
            f"{sample['difference'].mean():.3f} points"
        )

        print(
            f"Median daily difference: "
            f"{daily.median():.3f} points"
        )

        print(
            f"Positive daily differences: "
            f"{(daily > 0).mean() * 100:.2f}%"
        )

        print(
            f"95% confidence interval: "
            f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        )

print("\nAnalysis complete.")
