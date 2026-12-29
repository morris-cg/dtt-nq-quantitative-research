
import pandas as pd

df = pd.read_csv("data/NQ_1min_clean.csv")
df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

# Calculate gaps between consecutive observations
df["previous_time"] = df["datetime_et"].shift(1)
df["gap"] = df["datetime_et"] - df["previous_time"]

gaps = df[df["gap"] > pd.Timedelta(minutes=1)].copy()

# Extract useful information about each gap
gaps["previous_weekday"] = gaps["previous_time"].dt.day_name()
gaps["previous_hour"] = gaps["previous_time"].dt.hour
gaps["gap_minutes"] = gaps["gap"].dt.total_seconds() / 60

print("\n========== GAP ANALYSIS ==========")

print("\nTotal gaps:", len(gaps))

print("\nGap duration counts:")
print(gaps["gap"].value_counts().head(20))

print("\nGaps grouped by previous timestamp hour:")
print(gaps.groupby("previous_hour").size().sort_values(ascending=False))

print("\nGaps grouped by previous weekday:")
print(gaps.groupby("previous_weekday").size().sort_values(ascending=False))

print("\nFirst 30 gaps:")
print(
    gaps[[
        "previous_time",
        "datetime_et",
        "gap",
        "previous_weekday"
    ]].head(30).to_string(index=False)
)

print("\nLargest 20 gaps:")
print(
    gaps.nlargest(20, "gap_minutes")[[
        "previous_time",
        "datetime_et",
        "gap",
        "previous_weekday"
    ]].to_string(index=False)
)

# Inspect gaps of exactly two minutes
two_minute_gaps = gaps[
    gaps["gap"] == pd.Timedelta(minutes=2)
]

print("\nNumber of exactly 2-minute gaps:", len(two_minute_gaps))
print(two_minute_gaps[[
    "previous_time",
    "datetime_et"
]].head(20).to_string(index=False))

print("\n========== ANALYSIS COMPLETE ==========")
