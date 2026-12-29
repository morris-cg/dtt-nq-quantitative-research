
import pandas as pd

# Load datasets
one = pd.read_csv("data/NQ_1min_research.csv")
fifteen = pd.read_csv("data/NQ_15min_research.csv")

one["datetime_et"] = pd.to_datetime(one["datetime_et"])
fifteen["datetime_et"] = pd.to_datetime(fifteen["datetime_et"])

one["date"] = one["datetime_et"].dt.date
one["time"] = one["datetime_et"].dt.strftime("%H:%M")

# Relevant times from the Judas Model
important_times = ["09:53", "10:02", "10:07", "10:12", "10:20"]

results = []

for date, day in one.groupby("date"):

    day = day.sort_values("datetime_et")

    # Extract required candles
    candles = {}

    for t in important_times:
        match = day[day["time"] == t]

        if len(match) != 1:
            candles = None
            break

        candles[t] = match.iloc[0]

    if candles is None:
        continue

    # Pre-Judas liquidity range: 09:30-09:54
    pre = day[
        (day["time"] >= "09:30") &
        (day["time"] <= "09:54")
    ]

    # Main Judas interval: 09:55-10:20
    judas = day[
        (day["time"] >= "09:55") &
        (day["time"] <= "10:20")
    ]

    if len(pre) != 25 or len(judas) != 26:
        continue

    root = candles["09:53"]

    row = {
        "date": date,

        # Root candle
        "root_open": root["open"],
        "root_high": root["high"],
        "root_low": root["low"],
        "root_close": root["close"],
        "root_midpoint": (root["high"] + root["low"]) / 2,

        # Pre-Judas liquidity range
        "pre_high": pre["high"].max(),
        "pre_low": pre["low"].min(),

        # Judas interval
        "judas_open": judas.iloc[0]["open"],
        "judas_high": judas["high"].max(),
        "judas_low": judas["low"].min(),
        "judas_close": judas.iloc[-1]["close"],

        # Inner cycle candle closes
        "cycle_1_close": candles["10:02"]["close"],
        "cycle_2_close": candles["10:07"]["close"],
        "cycle_3_close": candles["10:12"]["close"],
        "interval_end_close": candles["10:20"]["close"],
    }

    results.append(row)

features = pd.DataFrame(results)

features.to_csv("data/judas_features.csv", index=False)

print("JUDAS RESEARCH DATASET")
print("----------------------")
print(f"Trading dates: {len(features):,}")
print(f"Columns: {len(features.columns)}")

print("\nFirst 10 observations:")
print(features.head(10).to_string(index=False))

print("\nSaved: data/judas_features.csv")
