import pandas as pd

# Load quality-controlled data
df = pd.read_csv("data/NQ_1min_review.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])

# Exclude flagged records from the primary research sample
df = df[df["quality_flag"] == "retain"].copy()

# Sort chronologically
df = df.sort_values("datetime_et").reset_index(drop=True)

# Calculate time between consecutive observations
df["minutes_since_previous"] = (
    df["datetime_et"].diff().dt.total_seconds() / 60
)

# Start a new segment whenever observations are not exactly
# one minute apart
df["new_segment"] = (
    df["minutes_since_previous"].ne(1)
)

df.loc[0, "new_segment"] = True

df["segment_id"] = (
    df["new_segment"].cumsum()
)

# Assign each observation to its futures trading date
df["session_date"] = (
    df["datetime_et"] + pd.Timedelta(hours=6)
).dt.date

print("\nFUTURES SESSION DATE CHECK")
print("--------------------------")

print(
    df[["datetime_et", "session_date"]]
    .head(10)
    .to_string(index=False)
)

print("\nNumber of futures trading dates:")
print(df["session_date"].nunique())


# Save research dataset
df.to_csv("data/NQ_1min_research.csv", index=False)

# Summary
print("RESEARCH DATASET SUMMARY")
print("------------------------")
print(f"Observations: {len(df):,}")
print(f"Continuous segments: {df['segment_id'].nunique():,}")

print("\nTime gaps:")
print(
    df["minutes_since_previous"]
    .value_counts()
    .head(10)
    .to_string()
)

print("\nLargest time gaps:")
print(
    df.nlargest(10, "minutes_since_previous")[
        ["datetime_et", "minutes_since_previous"]
    ].to_string(index=False)
)

print("\nSaved: data/NQ_1min_research.csv")

print("\nSESSION BOUNDARY CHECK")
print("----------------------")

check_times = [
    "2026-12-27 17:00",
    "2026-12-27 17:59",
    "2026-12-27 18:00",
    "2026-12-27 18:01",
]

for timestamp in check_times:
    row = df[df["datetime_et"] == pd.Timestamp(timestamp)]

    if not row.empty:
        print(
            row[["datetime_et", "session_date"]]
            .to_string(index=False)
        )
    else:
        print(f"{timestamp}: No observation")