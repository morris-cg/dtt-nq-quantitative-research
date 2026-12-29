
import pandas as pd
import numpy as np

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

# Confirm the dataset contains continuous-segment identifiers.
if "segment_id" not in df.columns:
    raise ValueError(
        "segment_id is missing from NQ_1min_research.csv"
    )

df = df.sort_values("datetime_et").reset_index(drop=True)

results = []

for date, day in df.groupby("date"):

    day = day.sort_values("datetime_et").reset_index(drop=True)

    pre = day[
        (day["time"] >= "09:30") &
        (day["time"] <= "09:54")
    ].reset_index(drop=True)

    judas = day[
        (day["time"] >= "09:55") &
        (day["time"] <= "10:20")
    ].reset_index(drop=True)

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

    events = []

    for direction, levels in [
        ("bearish", swing_highs),
        ("bullish", swing_lows)
    ]:

        for _, candle in judas.iterrows():

            if direction == "bearish":
                swept = any(
                    candle["high"] > level and candle["close"] < level
                    for level in levels
                )
            else:
                swept = any(
                    candle["low"] < level and candle["close"] > level
                    for level in levels
                )

            if swept:
                events.append({
                    "direction": direction,
                    "time": candle["datetime_et"],
                    "entry": candle["close"],
                    "segment_id": candle["segment_id"]
                })
                break

    for event in events:

        entry_time = event["time"]
        entry = event["entry"]
        direction = event["direction"]
        entry_segment = event["segment_id"]

        future = day[
            day["datetime_et"] > entry_time
        ].sort_values("datetime_et").reset_index(drop=True)

        for horizon in [5, 10, 15, 20]:

            window = future.head(horizon)

            if len(window) != horizon:
                continue

            # Require every future candle to be exactly one minute apart.
            expected_times = pd.date_range(
                start=entry_time + pd.Timedelta(minutes=1),
                periods=horizon,
                freq="1min"
            )

            if not window["datetime_et"].reset_index(drop=True).equals(
                pd.Series(expected_times)
            ):
                continue

            # Require the same continuous data segment.
            if not (window["segment_id"] == entry_segment).all():
                continue

            if direction == "bullish":
                signed_return = window.iloc[-1]["close"] - entry
                mfe = window["high"].max() - entry
                mae = entry - window["low"].min()

            else:
                signed_return = entry - window.iloc[-1]["close"]
                mfe = entry - window["low"].min()
                mae = window["high"].max() - entry

            results.append({
                "date": date,
                "direction": direction,
                "entry_time": entry_time,
                "entry": entry,
                "horizon": horizon,
                "signed_return_points": signed_return,
                "mfe_points": mfe,
                "mae_points": mae
            })

results = pd.DataFrame(results)

results.to_csv("data/sweep_outcomes.csv", index=False)

print("SWEEP OUTCOME ANALYSIS")
print("----------------------")

print(f"Total observations: {len(results):,}")

summary = results.groupby(
    ["direction", "horizon"]
).agg(
    observations=("signed_return_points", "count"),
    mean_return=("signed_return_points", "mean"),
    median_return=("signed_return_points", "median"),
    win_rate=("signed_return_points", lambda x: (x > 0).mean() * 100),
    mean_mfe=("mfe_points", "mean"),
    mean_mae=("mae_points", "mean")
)

print("\nOUTCOME SUMMARY")
print("---------------")
print(summary.round(3).to_string())

print("\nSaved: data/sweep_outcomes.csv")
