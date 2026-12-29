import pandas as pd
import numpy as np

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df = df.sort_values("datetime_et").reset_index(drop=True)

start = pd.Timestamp("2025-04-07 09:45:00")
end = pd.Timestamp("2025-04-07 10:30:00")

day = df[
    (df["datetime_et"] >= start)
    & (df["datetime_et"] <= end)
].copy()

day["close_change"] = day["close"].diff()
day["high_low_range"] = day["high"] - day["low"]
day["open_close_change"] = day["close"] - day["open"]

print("APRIL 7, 2025 — RAW PRICE INSPECTION")
print("====================================")

print("\nOBSERVATION COUNT:", len(day))
print("SEGMENT IDs:", day["segment_id"].unique())

print("\nMINUTE-BY-MINUTE DATA")
print(
    day[
        [
            "datetime_et",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_change",
            "high_low_range",
            "segment_id"
        ]
    ].to_string(index=False)
)

print("\nLARGEST ABSOLUTE CLOSE CHANGES")
print(
    day.reindex(
        day["close_change"].abs().sort_values(
            ascending=False
        ).index
    )[
        [
            "datetime_et",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_change",
            "segment_id"
        ]
    ].head(10).to_string(index=False)
)

print("\nLARGEST CANDLE RANGES")
print(
    day.nlargest(10, "high_low_range")[
        [
            "datetime_et",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "high_low_range",
            "segment_id"
        ]
    ].to_string(index=False)
)

print("\nPREVIOUS AND FOLLOWING DATA")
context = df[
    (df["datetime_et"] >= start - pd.Timedelta(minutes=5))
    & (df["datetime_et"] <= end + pd.Timedelta(minutes=5))
]

print(
    context[
        [
            "datetime_et",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "segment_id"
        ]
    ].to_string(index=False)
)

print("\nInspection complete.")