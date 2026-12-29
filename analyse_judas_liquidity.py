
import pandas as pd

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

TICK_SIZE = 0.25
results = []

for date, day in df.groupby("date"):

    pre = day[
        (day["time"] >= "09:30") &
        (day["time"] <= "09:54")
    ].copy()

    judas = day[
        (day["time"] >= "09:55") &
        (day["time"] <= "10:20")
    ].copy()

    if len(pre) != 25 or len(judas) != 26:
        continue

    # Convert prices into integer NQ ticks.
    pre["high_tick"] = (pre["high"] / TICK_SIZE).round().astype(int)
    pre["low_tick"] = (pre["low"] / TICK_SIZE).round().astype(int)

    judas["high_tick"] = (judas["high"] / TICK_SIZE).round().astype(int)
    judas["low_tick"] = (judas["low"] / TICK_SIZE).round().astype(int)

    # Repeated highs and lows before 09:55.
    high_counts = pre["high_tick"].value_counts()
    low_counts = pre["low_tick"].value_counts()

    equal_highs = high_counts[high_counts >= 2].index.tolist()
    equal_lows = low_counts[low_counts >= 2].index.tolist()

    # Check for sweeps and closes back through the level.
    bearish_sweeps = []
    bullish_sweeps = []

    for level in equal_highs:
        level_price = level * TICK_SIZE

        swept = judas[
            (judas["high"] > level_price) &
            (judas["close"] < level_price)
        ]

        if len(swept) > 0:
            bearish_sweeps.append({
                "level": level_price,
                "time": swept.iloc[0]["time"]
            })

    for level in equal_lows:
        level_price = level * TICK_SIZE

        swept = judas[
            (judas["low"] < level_price) &
            (judas["close"] > level_price)
        ]

        if len(swept) > 0:
            bullish_sweeps.append({
                "level": level_price,
                "time": swept.iloc[0]["time"]
            })

    results.append({
        "date": date,
        "equal_high_count": len(equal_highs),
        "equal_low_count": len(equal_lows),
        "bearish_sweep": int(len(bearish_sweeps) > 0),
        "bullish_sweep": int(len(bullish_sweeps) > 0),
        "bearish_sweep_time": (
            bearish_sweeps[0]["time"] if bearish_sweeps else None
        ),
        "bullish_sweep_time": (
            bullish_sweeps[0]["time"] if bullish_sweeps else None
        )
    })

features = pd.DataFrame(results)

features.to_csv("data/judas_liquidity.csv", index=False)

print("JUDAS LIQUIDITY ANALYSIS")
print("------------------------")

print(f"Trading sessions: {len(features):,}")

print("\nREPEATED LIQUIDITY LEVELS")
print("-------------------------")

print(f"Sessions with equal highs: {(features['equal_high_count'] > 0).sum():,}")
print(f"Sessions with equal lows: {(features['equal_low_count'] > 0).sum():,}")

print("\nLIQUIDITY SWEEPS")
print("----------------")

print(f"Bearish sweeps: {features['bearish_sweep'].sum():,}")
print(f"Bullish sweeps: {features['bullish_sweep'].sum():,}")

print("\nSWEEP FREQUENCY")

print(
    features[["bearish_sweep", "bullish_sweep"]]
    .mean()
    .mul(100)
    .round(2)
    .astype(str)
    .add("%")
    .to_string()
)

print("\nFIRST 15 OBSERVATIONS")
print("---------------------")
print(features.head(15).to_string(index=False))

print("\nSaved: data/judas_liquidity.csv")
