
import pandas as pd
import numpy as np

df = pd.read_csv("data/sweep_outcomes.csv")

# Reproducible bootstrap results.
rng = np.random.default_rng(42)

BOOTSTRAPS = 10000

print("TRADING-DAY CLUSTERED BOOTSTRAP")
print("--------------------------------")

for horizon in [5, 10, 15, 20]:

    sample = df[df["horizon"] == horizon].copy()

    # Average events within each trading day and direction.
    daily = sample.groupby(
        ["date", "direction"]
    )["signed_return_points"].mean().unstack()

    bearish = daily["bearish"].dropna()
    bullish = daily["bullish"].dropna()

    # Dates on which both directions occurred.
    paired = daily.dropna(subset=["bearish", "bullish"])

    if len(paired) < 20:
        print(f"\n{horizon}-minute horizon: insufficient paired dates")
        continue

    bearish_values = bearish.to_numpy()
    bullish_values = bullish.to_numpy()

    differences = (
        paired["bearish"] - paired["bullish"]
    ).to_numpy()

    # Bootstrap whole trading days for each direction.
    bearish_boot = np.empty(BOOTSTRAPS)
    bullish_boot = np.empty(BOOTSTRAPS)
    difference_boot = np.empty(BOOTSTRAPS)

    for i in range(BOOTSTRAPS):

        bearish_sample = rng.choice(
            bearish_values,
            size=len(bearish_values),
            replace=True
        )

        bullish_sample = rng.choice(
            bullish_values,
            size=len(bullish_values),
            replace=True
        )

        paired_sample = rng.choice(
            differences,
            size=len(differences),
            replace=True
        )

        bearish_boot[i] = bearish_sample.mean()
        bullish_boot[i] = bullish_sample.mean()
        difference_boot[i] = paired_sample.mean()

    bearish_ci = np.percentile(bearish_boot, [2.5, 97.5])
    bullish_ci = np.percentile(bullish_boot, [2.5, 97.5])
    difference_ci = np.percentile(
        difference_boot, [2.5, 97.5]
    )

    print(f"\n{horizon}-MINUTE HORIZON")
    print("----------------------")

    print(f"Bearish trading dates: {len(bearish)}")
    print(f"Bullish trading dates: {len(bullish)}")
    print(f"Paired trading dates: {len(paired)}")

    print(
        f"Bearish mean: {bearish_values.mean():.3f} points"
    )
    print(
        f"Bearish 95% CI: [{bearish_ci[0]:.3f}, "
        f"{bearish_ci[1]:.3f}]"
    )

    print(
        f"Bullish mean: {bullish_values.mean():.3f} points"
    )
    print(
        f"Bullish 95% CI: [{bullish_ci[0]:.3f}, "
        f"{bullish_ci[1]:.3f}]"
    )

    print(
        f"Paired bearish-bullish difference: "
        f"{differences.mean():.3f} points"
    )
    print(
        f"Difference 95% CI: "
        f"[{difference_ci[0]:.3f}, "
        f"{difference_ci[1]:.3f}]"
    )

print("\nBootstrap complete.")
