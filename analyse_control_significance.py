
import pandas as pd
import numpy as np

df = pd.read_csv("data/matched_control_outcomes.csv")

rng = np.random.default_rng(42)
BOOTSTRAPS = 10000

print("MATCHED SWEEP VS CONTROL SIGNIFICANCE")
print("-------------------------------------")

for direction in ["bearish", "bullish"]:

    for horizon in [5, 10, 15, 20]:

        sample = df[
            (df["direction"] == direction) &
            (df["horizon"] == horizon)
        ]

        paired = sample.pivot(
            index=["matched_id", "date"],
            columns="group",
            values="signed_return_points"
        ).dropna()

        paired["difference"] = (
            paired["sweep"] - paired["control"]
        )

        # Average matched differences within each date.
        daily = paired.groupby("date")["difference"].mean()

        values = daily.to_numpy()
        n = len(values)

        bootstrap = np.empty(BOOTSTRAPS)

        for i in range(BOOTSTRAPS):

            indices = rng.integers(0, n, size=n)

            bootstrap[i] = values[indices].mean()

        ci = np.percentile(bootstrap, [2.5, 97.5])

        print(f"\n{direction.upper()} — {horizon} MINUTES")
        print("--------------------------------")

        print(f"Matched events: {len(paired)}")
        print(f"Trading dates: {n}")

        print(
            f"Mean sweep-control difference: "
            f"{paired['difference'].mean():.3f} points"
        )

        print(
            f"Median difference: "
            f"{paired['difference'].median():.3f} points"
        )

        print(
            f"Sweep outperformed control: "
            f"{(paired['difference'] > 0).mean() * 100:.2f}%"
        )

        print(
            f"95% confidence interval: "
            f"[{ci[0]:.3f}, {ci[1]:.3f}]"
        )

print("\nAnalysis complete.")
