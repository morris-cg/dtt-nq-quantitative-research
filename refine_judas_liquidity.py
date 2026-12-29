
import pandas as pd

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

TICK_SIZE = 0.25
TOLERANCE = 1  # One tick

results = []

for date, day in df.groupby("date"):

    pre = day[
        (day["time"] >= "09:30") &
        (day["time"] <= "09:54")
    ].sort_values("datetime_et").reset_index(drop=True)

    judas = day[
        (day["time"] >= "09:55") &
        (day["time"] <= "10:20")
    ].sort_values("datetime_et").reset_index(drop=True)

    if len(pre) != 25 or len(judas) != 26:
        continue

    swing_highs = []
    swing_lows = []

    # Find confirmed local swing points.
    # Two candles on either side must be available.
    for i in range(2, len(pre) - 2):

        high = pre.loc[i, "high"]
        low = pre.loc[i, "low"]

        previous = pre.iloc[i-2:i]
        following = pre.iloc[i+1:i+3]

        if (
            high >= previous["high"].max()
            and high > following["high"].max()
        ):
            swing_highs.append(round(high / TICK_SIZE))

        if (
            low <= previous["low"].min()
            and low < following["low"].min()
        ):
            swing_lows.append(round(low / TICK_SIZE))

    def repeated_levels(points):
        levels = []

        for point in points:
            nearby = [
                other for other in points
                if abs(point - other) <= TOLERANCE
            ]

            if len(nearby) >= 2:
                level = round(sum(nearby) / len(nearby))
                if level not in levels:
                    levels.append(level)

        return levels

    equal_highs = repeated_levels(swing_highs)
    equal_lows = repeated_levels(swing_lows)

    bearish_event = None
    bullish_event = None

    # First qualifying bearish sweep.
    for _, candle in judas.iterrows():
        for level in equal_highs:
            price = level * TICK_SIZE

            if candle["high"] > price and candle["close"] < price:
                bearish_event = {
                    "time": candle["time"],
                    "level": price
                }
                break

        if bearish_event:
            break

    # First qualifying bullish sweep.
    for _, candle in judas.iterrows():
        for level in equal_lows:
            price = level * TICK_SIZE

            if candle["low"] < price and candle["close"] > price:
                bullish_event = {
                    "time": candle["time"],
                    "level": price
                }
                break

        if bullish_event:
            break

    results.append({
        "date": date,
        "swing_highs": len(swing_highs),
        "swing_lows": len(swing_lows),
        "equal_high_levels": len(equal_highs),
        "equal_low_levels": len(equal_lows),
        "bearish_sweep": int(bearish_event is not None),
        "bullish_sweep": int(bullish_event is not None),
        "bearish_sweep_time": (
            bearish_event["time"] if bearish_event else None
        ),
        "bullish_sweep_time": (
            bullish_event["time"] if bullish_event else None
        )
    })

features = pd.DataFrame(results)

features.to_csv("data/judas_liquidity_refined.csv", index=False)

print("REFINED JUDAS LIQUIDITY ANALYSIS")
print("--------------------------------")

print(f"Trading sessions: {len(features):,}")

print("\nSWING POINTS")
print("------------")
print(f"Average swing highs: {features['swing_highs'].mean():.2f}")
print(f"Average swing lows: {features['swing_lows'].mean():.2f}")

print("\nREPEATED LIQUIDITY LEVELS")
print("-------------------------")
print(
    f"Sessions with equal highs: "
    f"{(features['equal_high_levels'] > 0).sum():,}"
)
print(
    f"Sessions with equal lows: "
    f"{(features['equal_low_levels'] > 0).sum():,}"
)

print("\nSWEEP RESULTS")
print("-------------")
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
print(features.head(15).to_string(index=False))

print("\nSaved: data/judas_liquidity_refined.csv")
