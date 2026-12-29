
import pandas as pd

# Load the research dataset
df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])

df = df.sort_values("datetime_et").copy()

# Use timestamps as the index
df = df.set_index("datetime_et")

# Resample into 15-minute candles.
# Only keep complete, uninterrupted 15-minute periods.
df["valid_minute"] = 1

ohlc = df.resample(
    "15min",
    origin="start_day"
).agg({
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
    "volume": "sum",
    "valid_minute": "sum",
    "segment_id": "nunique"
})

# Require all 15 minutes and one continuous segment
ohlc = ohlc[
    (ohlc["valid_minute"] == 15) &
    (ohlc["segment_id"] == 1)
].copy()

ohlc = ohlc.drop(
    columns=["valid_minute", "segment_id"]
)

ohlc.to_csv("data/NQ_15min_research.csv")

print("15-MINUTE DATASET")
print("-----------------")
print(f"Total candles: {len(ohlc):,}")
print(f"First candle: {ohlc.index.min()}")
print(f"Last candle: {ohlc.index.max()}")

print("\nFirst 10 candles:")
print(ohlc.head(10).to_string())

print("\nSaved: data/NQ_15min_research.csv")
