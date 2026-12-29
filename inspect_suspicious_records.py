
import pandas as pd

df = pd.read_csv("data/NQ_1min_clean.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

targets = [
    pd.Timestamp("2026-11-22 23:17"),
    pd.Timestamp("2026-12-09 16:40"),
    pd.Timestamp("2026-11-23 08:55"),
]

for timestamp in targets:
    matches = df.index[df["datetime_et"] == timestamp]

    if len(matches) == 0:
        print(f"\nTimestamp not found: {timestamp}")
        continue

    index = matches[0]

    print(f"\n========== {timestamp} ==========")

    start = max(0, index - 8)
    end = min(len(df), index + 9)

    print(
        df.iloc[start:end].to_string(index=False)
    )

print("\n========== INSPECTION COMPLETE ==========")
