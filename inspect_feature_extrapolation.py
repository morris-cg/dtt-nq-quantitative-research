import pandas as pd
import numpy as np

df = pd.read_csv("data/sequence_forecasting_dataset.csv")

features = [
    "pre_realised_volatility_5",
    "pre_realised_volatility_20",
    "pre_range_20",
    "pre_total_movement_20"
]

# Use the same historical training period as the 2025 model.
train = df[
    (df["year"] < 2025)
    & (df["horizon"] == 5)
]

# April 7 test observations.
test = df[
    (df["date"].astype(str).str[:10] == "2025-04-07")
    & (df["horizon"] == 5)
]

print("\nFEATURE EXTRAPOLATION AUDIT")
print("===========================")

print("Training observations:", len(train))
print("April 7 observations:", len(test))

for feature in features:

    values = train[feature]

    print(f"\nFEATURE: {feature}")

    print("Training distribution:")
    print(values.describe().round(3))

    print("\nApril 7 distribution:")
    print(test[feature].describe().round(3))

    print("\nApril 7 versus training maximum:")

    print(
        test[feature].max() / values.max()
    )

    print("\nApril 7 observations above training 99th percentile:")

    print(
        (
            test[feature] > values.quantile(0.99)
        ).sum(),
        "/",
        len(test)
    )

print("\nAPRIL 7 FEATURE OBSERVATIONS")
print("============================")

print(
    test[
        ["timestamp"] + features
    ].to_string(index=False)
)

print("\nAudit complete.")