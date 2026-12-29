
import pandas as pd
import numpy as np

bars = pd.read_csv("data/NQ_1min_research.csv")
events = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
bars["date"] = bars["datetime_et"].dt.strftime("%Y-%m-%d")
bars["time"] = bars["datetime_et"].dt.strftime("%H:%M")

events["date"] = events["date"].astype(str)

# --------------------------------------------------
# BUILD TIMESTAMP LOOKUP
# --------------------------------------------------

bar_lookup = {
    row.datetime_et: row
    for row in bars.itertuples(index=False)
}

# --------------------------------------------------
# IDENTIFY ALL SWEEP TIMES
# --------------------------------------------------

sweep_timestamps = set()

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_timestamps.add((row.date, row.bearish_time))

    if row.bullish_sweep == 1:
        sweep_timestamps.add((row.date, row.bullish_time))

# --------------------------------------------------
# CALCULATE FORWARD RETURNS
# --------------------------------------------------

def get_returns(date, time):

    entry_time = pd.Timestamp(f"{date} {time}")
    entry = bar_lookup.get(entry_time)

    if entry is None:
        return None

    future = []

    for i in range(1, 21):

        bar = bar_lookup.get(
            entry_time + pd.Timedelta(minutes=i)
        )

        if bar is None:
            return None

        if bar.segment_id != entry.segment_id:
            return None

        future.append(bar)

    return {
        h: future[h - 1].close - entry.close
        for h in [5, 10, 15, 20]
    }

# --------------------------------------------------
# CACHE ALL VALID RETURNS
# --------------------------------------------------

print("Building return cache...")

return_cache = {}

for i, row in enumerate(bars.itertuples(index=False)):

    key = (row.date, row.time)

    if key not in return_cache:
        return_cache[key] = get_returns(*key)

    if i % 200000 == 0:
        print(f"Processed {i:,} bars.")

# --------------------------------------------------
# BUILD SWEEP EVENTS
# --------------------------------------------------

sweep_events = []

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_events.append({
            "date": row.date,
            "time": row.bearish_time,
            "direction": "bearish"
        })

    if row.bullish_sweep == 1:
        sweep_events.append({
            "date": row.date,
            "time": row.bullish_time,
            "direction": "bullish"
        })

# --------------------------------------------------
# MATCH AGAINST ALL ELIGIBLE DATES
# --------------------------------------------------

results = []

for event_number, event in enumerate(sweep_events):

    event_date = event["date"]
    event_time = event["time"]
    direction = event["direction"]

    sweep_returns = return_cache.get(
        (event_date, event_time)
    )

    if sweep_returns is None:
        continue

    sign = -1 if direction == "bearish" else 1

    control_returns = []

    for row in events.itertuples(index=False):

        control_date = row.date

        if control_date == event_date:
            continue

        control_key = (control_date, event_time)

        if control_key in sweep_timestamps:
            continue

        returns = return_cache.get(control_key)

        if returns is not None:
            control_returns.append(returns)

    if not control_returns:
        continue

    for horizon in [5, 10, 15, 20]:

        average_control = np.mean([
            r[horizon] for r in control_returns
        ])

        results.append({
            "event_date": event_date,
            "event_time": event_time,
            "direction": direction,
            "horizon": horizon,
            "sweep_return": sign * sweep_returns[horizon],
            "control_return": sign * average_control,
            "control_count": len(control_returns)
        })

    if event_number % 100 == 0:
        print(f"Processed events: {event_number}")

# --------------------------------------------------
# SAVE AND SUMMARISE
# --------------------------------------------------

output = pd.DataFrame(results)

output["difference"] = (
    output["sweep_return"] - output["control_return"]
)

output.to_csv(
    "data/all_cross_date_control_outcomes.csv",
    index=False
)

print("\nALL-CONTROL ANALYSIS")
print("--------------------")

print(f"Matched events: {output['event_date'].nunique()} dates represented")
print(f"Event observations: {len(output)}")

print("\nSUMMARY")

print(
    output.groupby(["direction", "horizon"])[
        ["sweep_return", "control_return", "difference", "control_count"]
    ].mean().round(3)
)

print("\nSaved: data/all_cross_date_control_outcomes.csv")
print("Analysis complete.")
