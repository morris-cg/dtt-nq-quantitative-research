
import pandas as pd

df = pd.read_csv("data/NQ_1min_clean.csv")
df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

df["gap"] = df["datetime_et"].diff()

# Focus on gaps between 2 and 15 minutes
short_gaps = df[
    (df["gap"] >= pd.Timedelta(minutes=2)) &
    (df["gap"] <= pd.Timedelta(minutes=15))
]

print("\n========== SHORT GAP INSPECTION ==========")

print("\nGap counts:")
print(short_gaps["gap"].value_counts().sort_index())

# Inspect representative examples of each gap duration
for duration in short_gaps["gap"].drop_duplicates().sort_values():
    examples = short_gaps[short_gaps["gap"] == duration].head(3)

    print(f"\n--- Examples: {duration} ---")

    for _, row in examples.iterrows():
        timestamp = row["datetime_et"]

        context = df[
            (df["datetime_et"] >= timestamp - pd.Timedelta(minutes=3)) &
            (df["datetime_et"] <= timestamp + pd.Timedelta(minutes=2))
        ]

        print("\n", context.to_string(index=False))

print("\n========== INSPECTION COMPLETE ==========")
