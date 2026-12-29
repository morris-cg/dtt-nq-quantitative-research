
import pandas as pd
import numpy as np

df = pd.read_csv("data/sweep_outcomes.csv")

rng = np.random.default_rng(42)
BOOTSTRAPS = 10000

print("PAIRED DIRECTIONAL ANALYSIS")
print("---------------------------")

for horizon in [5, 10, 15, 20]:

    sample = df[df["horizon"] == horizon]

    daily = sample.groupby(
        ["date", "direction"]
    )["signed_return_points"].mean().unstack()

    # Only retain dates with both directions.
    paired = daily.dropna(
        subset=["bearish", "bullish"]
    )

    bearish = paired["bearish"].to_numpy()
    bullish = paired["bullish"].to_numpy()

    difference = bearish - bullish

    n = len(paired)

    # Resample paired dates together.
    bootstrap = np.empty(BOOTSTRAPS)

    for i in range(BOOTSTRAPS):

        indices = rng.integers(0, n, size=n)

        sampled_bearish = bearish[indices]
        sampled_bullish = bullish[indices]

        bootstrap[i] = (
            sampled_bearish - sampled_bullish
        ).mean()

    ci = np.percentile(bootstrap, [2.5, 97.5])

    print(f"\n{horizon}-MINUTE HORIZON")
    print("----------------------")

    print(f"Paired trading dates: {n}")

    print(f"Bearish mean: {bearish.mean():.3f}")
    print(f"Bullish mean: {bullish.mean():.3f}")

    print(f"Mean paired difference: {difference.mean():.3f}")

    print(f"Difference standard deviation: {difference.std(ddof=1):.3f}")

    print(
        f"95% confidence interval: "
        f"[{ci[0]:.3f}, {ci[1]:.3f}]"
    )

    print(
        f"Percentage of dates bearish > bullish: "
        f"{(difference > 0).mean() * 100:.2f}%"
    )

print("\nAnalysis complete.")
