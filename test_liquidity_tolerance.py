
import pandas as pd

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

TICK_SIZE = 0.25
TOLERANCES = [1, 2, 4]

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

    for i in range(2, len(pre) - 2):

        previous = pre.iloc[i-2:i]
        following = pre.iloc[i+1:i+3]

        high = pre.loc[i, "high"]
        low = pre.loc[i, "low"]

        if high >= previous["high"].max() and high > following["high"].max():
            swing_highs.append(high)

        if low <= previous["low"].min() and low < following["low"].min():
            swing_lows.append(low)

    for tolerance in TOLERANCES:

        tolerance_points = tolerance * TICK_SIZE

        equal_highs = [
            level for level in swing_highs
            if sum(abs(other - level) <= tolerance_points
                   for other in swing_highs) >= 2
        ]

        equal_lows = [
            level for level in swing_lows
            if sum(abs(other - level) <= tolerance_points
                   for other in swing_lows) >= 2
        ]

        bearish = False
        bullish = False

        for _, candle in judas.iterrows():

            if not bearish:
                bearish = any(
                    candle["high"] > level and
                    candle["close"] < level
                    for level in equal_highs
                )

            if not bullish:
                bullish = any(
                    candle["low"] < level and
                    candle["close"] > level
                    for level in equal_lows
                )

        results.append({
            "tolerance_ticks": tolerance,
            "date": date,
            "equal_high": int(len(equal_highs) > 0),
            "equal_low": int(len(equal_lows) > 0),
            "bearish_sweep": int(bearish),
            "bullish_sweep": int(bullish)
        })

results = pd.DataFrame(results)

summary = results.groupby("tolerance_ticks").agg(
    sessions=("date", "count"),
    equal_high_sessions=("equal_high", "sum"),
    equal_low_sessions=("equal_low", "sum"),
    bearish_sweeps=("bearish_sweep", "sum"),
    bullish_sweeps=("bullish_sweep", "sum")
)

summary["bearish_sweep_pct"] = (
    summary["bearish_sweeps"] / summary["sessions"] * 100
)

summary["bullish_sweep_pct"] = (
    summary["bullish_sweeps"] / summary["sessions"] * 100
)

print("LIQUIDITY TOLERANCE SENSITIVITY")
print("--------------------------------")
print(summary.round(2).to_string())

results.to_csv("data/liquidity_tolerance_results.csv", index=False)

print("\nSaved: data/liquidity_tolerance_results.csv")
