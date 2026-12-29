import pandas as pd

df = pd.read_csv("data/NQ_15min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

print("15-MINUTE DATA VALIDATION")
print("-------------------------")

# Basic checks
print(f"Total candles: {len(df):,}")
print(f"Missing values: {df.isna().sum().sum():,}")
print(f"Duplicate timestamps: {df['datetime_et'].duplicated().sum():,}")

# Check OHLC validity
invalid_ohlc = df[
    (df["high"] < df["low"]) |
    (df["high"] < df["open"]) |
    (df["high"] < df["close"]) |
    (df["low"] > df["open"]) |
    (df["low"] > df["close"])
]

print(f"Invalid OHLC candles: {len(invalid_ohlc):,}")

# Check timestamp alignment
misaligned = df[
    (df["datetime_et"].dt.minute % 15 != 0) |
    (df["datetime_et"].dt.second != 0)
]

print(f"Misaligned timestamps: {len(misaligned):,}")

# Time differences
df["time_diff"] = df["datetime_et"].diff().dt.total_seconds() / 60

print("\nTIME DIFFERENCE DISTRIBUTION")
print("----------------------------")
print(df["time_diff"].value_counts().head(10).to_string())

# Inspect New York morning data
ny_data = df[
    (df["datetime_et"].dt.hour == 9) |
    ((df["datetime_et"].dt.hour == 10) &
     (df["datetime_et"].dt.minute <= 30))
]

print("\nNEW YORK MORNING SAMPLE")
print("-----------------------")
print(ny_data.head(20).to_string(index=False))