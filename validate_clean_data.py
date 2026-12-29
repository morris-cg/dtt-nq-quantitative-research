
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/NQ_1min_clean.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

print("\n========== CLEAN DATA VALIDATION ==========")

# 1. Basic dataset information
print("\nTotal observations:", len(df))
print("First timestamp:", df["datetime_et"].min())
print("Last timestamp:", df["datetime_et"].max())

# 2. Missing values
print("\nMissing values:")
print(df.isna().sum())

# 3. Duplicate timestamps
print("\nDuplicate timestamps:", df["datetime_et"].duplicated().sum())

# 4. Zero-volume observations
zero_volume = df[df["volume"] == 0]

print("\nZero-volume observations:", len(zero_volume))
print("Percentage of dataset:", round(len(zero_volume) / len(df) * 100, 4), "%")

# 5. Flat OHLC bars
flat_bars = df[
    (df["open"] == df["high"]) &
    (df["open"] == df["low"]) &
    (df["open"] == df["close"])
]

print("\nCompletely flat OHLC bars:", len(flat_bars))

# 6. Invalid OHLC relationships
invalid_ohlc = df[
    (df["high"] < df["low"]) |
    (df["high"] < df[["open", "close"]].max(axis=1)) |
    (df["low"] > df[["open", "close"]].min(axis=1))
]

print("\nInvalid OHLC records:", len(invalid_ohlc))

# 7. Time differences between consecutive observations
time_diffs = df["datetime_et"].diff()

print("\nTime difference distribution:")
print(time_diffs.value_counts().head(10))

print("\nGaps greater than one minute:", (time_diffs > pd.Timedelta(minutes=1)).sum())

print("\nLargest time gaps:")
print(time_diffs.nlargest(10))

print("\n========== VALIDATION COMPLETE ==========")
