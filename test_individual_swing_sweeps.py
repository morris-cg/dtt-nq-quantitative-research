
import pandas as pd

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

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

    # Identify confirmed swing points.
    for i in range(2, len(pre) - 2):

        previous = pre.iloc[i-2:i]
        following = pre.iloc[i+1:i+3]

        high = pre.loc[i, "high"]
        low = pre.loc[i, "low"]

        if high >= previous["high"].max() and high > following["high"].max():
            swing_highs.append(high)

        if low <= previous["low"].min() and low < following["low"].min():
            swing_lows.append(low)

    bearish_event = None
    bullish_event = None

    # Find first bearish sweep of any confirmed swing high.
    for _, candle in judas.iterrows():

        for level in swing_highs:

            if candle["high"] > level and candle["close"] < level:

                bearish_event = {
                    "time": candle["time"],
                    "level": level
                }
                break

        if bearish_event:
            break

    # Find first bullish sweep of any confirmed swing low.
    for _, candle in judas.iterrows():

        for level in swing_lows:

            if candle["low"] < level and candle["close"] > level:

                bullish_event = {
                    "time": candle["time"],
                    "level": level
                }
                break

        if bullish_event:
            break

    results.append({
        "date": date,
        "swing_highs": len(swing_highs),
        "swing_lows": len(swing_lows),
        "bearish_sweep": int(bearish_event is not None),
        "bullish_sweep": int(bullish_event is not None),
        "bearish_time": bearish_event["time"] if bearish_event else None,
        "bullish_time": bullish_event["time"] if bullish_event else None
    })

results = pd.DataFrame(results)

results.to_csv(
    "data/individual_swing_sweeps.csv",
    index=False
)

print("INDIVIDUAL SWING SWEEP ANALYSIS")
print("--------------------------------")

print(f"Sessions: {len(results):,}")

print("\nSWEEP RESULTS")
print("-------------")

print(f"Bearish sweeps: {results['bearish_sweep'].sum():,}")
print(f"Bullish sweeps: {results['bullish_sweep'].sum():,}")

print("\nSWEEP FREQUENCY")

print(
    results[["bearish_sweep", "bullish_sweep"]]
    .mean()
    .mul(100)
    .round(2)
    .astype(str)
    .add("%")
    .to_string()
)

print("\nFIRST 15 OBSERVATIONS")
print(results.head(15).to_string(index=False))

print("\nSaved: data/individual_swing_sweeps.csv")
