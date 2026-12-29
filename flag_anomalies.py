import pandas as pd

# Load the cleaned source dataset
df = pd.read_csv("data/NQ_1min_clean.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])

# Default classification
df["quality_flag"] = "retain"

# Records requiring exclusion or further investigation
flags = {
    "2026-10-30 15:03:00": "exclude_likely_corrupt",
    "2026-11-09 05:46:00": "quarantine_suspicious",
    "2026-11-22 23:17:00": "exclude_likely_corrupt",
    "2026-12-09 16:40:00": "quarantine_suspicious",
}

for timestamp, flag in flags.items():
    timestamp = pd.Timestamp(timestamp)

    df.loc[
        df["datetime_et"] == timestamp,
        "quality_flag"
    ] = flag

# Save separate review dataset
df.to_csv("data/NQ_1min_review.csv", index=False)

# Display flagged records
flagged = df[df["quality_flag"] != "retain"]

print("QUALITY CONTROL SUMMARY")
print("-----------------------")
print(f"Total observations: {len(df):,}")
print(f"Flagged observations: {len(flagged)}")

print("\nFlagged records:")
print(flagged[
    ["datetime_et", "open", "high", "low", "close",
     "volume", "quality_flag"]
].to_string(index=False))

print("\nSaved: data/NQ_1min_review.csv")