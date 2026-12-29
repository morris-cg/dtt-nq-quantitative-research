
import pandas as pd

# Load the complete dataset
df = pd.read_csv("data/NQ_1min.csv")

# Convert timestamps into datetime format
df["datetime_et"] = pd.to_datetime(df["datetime_et"])

# Sort chronologically
df = df.sort_values("datetime_et")

print("\n========== DATASET AUDIT ==========")

# Basic information
print("\nTotal observations:", len(df))
print("First timestamp:", df["datetime_et"].min())
print("Last timestamp:", df["datetime_et"].max())

# Number of trading dates
print("\nUnique dates:", df["datetime_et"].dt.date.nunique())

# Check missing values
print("\nMissing values:")
print(df.isna().sum())

# Check duplicate timestamps
print("\nDuplicate timestamps:", df["datetime_et"].duplicated().sum())

# Check whether data is chronologically ordered
print("\nChronologically ordered:", df["datetime_et"].is_monotonic_increasing)

# Observations per date
daily_counts = df.groupby(df["datetime_et"].dt.date).size()

print("\nObservations per date:")
print(daily_counts.describe())

print("\nFirst 10 dates:")
print(daily_counts.head(10))

print("\nLast 10 dates:")
print(daily_counts.tail(10))

print("\n========== END OF AUDIT ==========")


# ── DUPLICATE TIMESTAMP INVESTIGATION ──

duplicates = df[
    df["datetime_et"].duplicated(keep=False)
].sort_values("datetime_et")

print("\n========== DUPLICATE INVESTIGATION ==========")

print("\nNumber of duplicated rows:", len(duplicates))

print("\nDuplicate records:")
print(duplicates.to_string(index=False))

# Check whether duplicate timestamps have identical prices
duplicate_groups = duplicates.groupby("datetime_et")

conflicting = []

for timestamp, group in duplicate_groups:
    if group[["open", "high", "low", "close", "volume"]].drop_duplicates().shape[0] > 1:
        conflicting.append(timestamp)

print("\nNumber of conflicting timestamps:", len(conflicting))

print("\n========== END INVESTIGATION ==========")
