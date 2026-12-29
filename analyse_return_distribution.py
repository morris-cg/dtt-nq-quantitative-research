
import pandas as pd
import numpy as np
import math

df = pd.read_csv("data/sweep_outcomes.csv")

results = []

for (direction, horizon), group in df.groupby(
    ["direction", "horizon"]
):

    returns = group["signed_return_points"].dropna().sort_values()

    n = len(returns)

    # Remove the lowest and highest 5% of observations.
    trim = math.floor(n * 0.05)

    if n > 2 * trim:
        trimmed = returns.iloc[trim:n-trim]
    else:
        trimmed = returns

    # Calculate contribution from the largest 5%
    # of positive-return observations.
    positive = returns[returns > 0].sort_values(
        ascending=False
    )

    top_count = max(1, math.ceil(len(positive) * 0.05))

    top_positive_sum = positive.head(top_count).sum()
    total_positive_sum = positive.sum()

    if total_positive_sum > 0:
        top_positive_contribution = (
            top_positive_sum / total_positive_sum
        ) * 100
    else:
        top_positive_contribution = np.nan

    results.append({
        "direction": direction,
        "horizon": horizon,
        "observations": n,
        "std_dev": returns.std(),
        "p10": returns.quantile(0.10),
        "p90": returns.quantile(0.90),
        "trimmed_mean": trimmed.mean(),
        "top_5pct_positive_contribution": top_positive_contribution
    })

summary = pd.DataFrame(results)

print("RETURN DISTRIBUTION ANALYSIS")
print("----------------------------")

print(summary.round(3).to_string(index=False))

summary.to_csv(
    "data/return_distribution_analysis.csv",
    index=False
)

print("\nSaved: data/return_distribution_analysis.csv")
