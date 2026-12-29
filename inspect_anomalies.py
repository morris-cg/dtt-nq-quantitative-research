
import pandas as pd

df = pd.read_csv("data/NQ_1min_clean.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

# Calculate price movement statistics
df["bar_range"] = df["high"] - df["low"]
df["previous_close"] = df["close"].shift(1)
df["close_change"] = df["close"] - df["previous_close"]
df["absolute_close_change"] = df["close_change"].abs()

print("\n========== PRICE ANOMALY ANALYSIS ==========")

print("\nTop 20 largest candle ranges:")
print(
    df.nlargest(20, "bar_range")[
        ["datetime_et", "open", "high", "low", "close",
         "volume", "bar_range"]
    ].to_string(index=False)
)

print("\nTop 20 largest close-to-close changes:")
print(
    df.nlargest(20, "absolute_close_change")[
        ["datetime_et", "previous_close", "close",
         "close_change", "volume"]
    ].to_string(index=False)
)

# Inspect suspicious timestamps and their neighbouring records
targets = [
    pd.Timestamp("2026-10-30 15:03"),
    pd.Timestamp("2026-11-09 05:46")
]

for timestamp in targets:
    matches = df.index[df["datetime_et"] == timestamp]

    if len(matches) == 0:
        print(f"\nTimestamp not found: {timestamp}")
        continue

    index = matches[0]

    print(f"\n--- Context around {timestamp} ---")

    start = max(0, index - 4)
    end = min(len(df), index + 5)

    print(
        df.iloc[start:end][
            ["datetime_et", "open", "high", "low", "close",
             "volume", "bar_range", "close_change"]
        ].to_string(index=False)
    )

print("\n========== ANALYSIS COMPLETE ==========")
