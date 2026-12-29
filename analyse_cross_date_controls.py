
import pandas as pd
import numpy as np

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

bars = pd.read_csv("data/NQ_1min_research.csv")
events = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
bars["date"] = bars["datetime_et"].dt.strftime("%Y-%m-%d")
bars["time"] = bars["datetime_et"].dt.strftime("%H:%M")

events["date"] = events["date"].astype(str)

print("Data loaded.")

# --------------------------------------------------
# BUILD FAST TIMESTAMP LOOKUP
# --------------------------------------------------

bar_lookup = {}

for row in bars.itertuples(index=False):
    bar_lookup[row.datetime_et] = row

print("Timestamp lookup built.")

# --------------------------------------------------
# BUILD EVENT LOOKUPS
# --------------------------------------------------

sweep_timestamps = set()

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_timestamps.add((row.date, row.bearish_time))

    if row.bullish_sweep == 1:
        sweep_timestamps.add((row.date, row.bullish_time))


# --------------------------------------------------
# FORWARD RETURN FUNCTION
# --------------------------------------------------

def get_forward_returns(date, time):

    entry_time = pd.Timestamp(f"{date} {time}")

    entry = bar_lookup.get(entry_time)

    if entry is None:
        return None

    future_times = [
        entry_time + pd.Timedelta(minutes=i)
        for i in range(1, 21)
    ]

    future = []

    for timestamp in future_times:

        bar = bar_lookup.get(timestamp)

        if bar is None:
            return None

        if bar.segment_id != entry.segment_id:
            return None

        future.append(bar)

    returns = {}

    for horizon in [5, 10, 15, 20]:

        returns[horizon] = (
            future[horizon - 1].close - entry.close
        )

    return returns


# --------------------------------------------------
# PRECOMPUTE VALID RETURNS
# --------------------------------------------------

print("Calculating forward returns...")

return_cache = {}

for i, row in enumerate(bars.itertuples(index=False)):

    key = (row.date, row.time)

    if key not in return_cache:
        return_cache[key] = get_forward_returns(
            row.date,
            row.time
        )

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
            "direction": "bearish",
            "time": row.bearish_time
        })

    if row.bullish_sweep == 1:
        sweep_events.append({
            "date": row.date,
            "direction": "bullish",
            "time": row.bullish_time
        })


# --------------------------------------------------
# MATCH CONTROLS ACROSS DATES
# --------------------------------------------------

rng = np.random.default_rng(42)

used_controls = set()
results = []

matched_id = 0

for event_number, event in enumerate(sweep_events):

    event_date = event["date"]
    event_time = event["time"]
    direction = event["direction"]

    sweep_returns = return_cache.get(
        (event_date, event_time)
    )

    if sweep_returns is None:
        continue

    candidates = []

    for row in events.itertuples(index=False):

        control_date = row.date

        if control_date == event_date:
            continue

        control_key = (control_date, event_time)

        if control_key in sweep_timestamps:
            continue

        if control_key in used_controls:
            continue

        control_returns = return_cache.get(control_key)

        if control_returns is None:
            continue

        candidates.append(
            (control_date, control_returns)
        )

    if not candidates:
        continue

    selected_index = rng.integers(len(candidates))

    control_date, control_returns = candidates[selected_index]

    used_controls.add((control_date, event_time))

    matched_id += 1

    sign = -1 if direction == "bearish" else 1

    for horizon in [5, 10, 15, 20]:

        results.append({
            "matched_id": matched_id,
            "event_date": event_date,
            "control_date": control_date,
            "direction": direction,
            "event_time": event_time,
            "observation_time": event_time,
            "horizon": horizon,
            "group": "sweep",
            "signed_return_points": sign * sweep_returns[horizon]
        })

        results.append({
            "matched_id": matched_id,
            "event_date": event_date,
            "control_date": control_date,
            "direction": direction,
            "event_time": event_time,
            "observation_time": event_time,
            "horizon": horizon,
            "group": "control",
            "signed_return_points": sign * control_returns[horizon]
        })

    if event_number % 100 == 0:
        print(f"Matched events processed: {event_number}")


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output = pd.DataFrame(results)

output.to_csv(
    "data/cross_date_control_outcomes.csv",
    index=False
)

print("\nCROSS-DATE MATCHED CONTROL ANALYSIS")
print("-----------------------------------")

print(f"Original sweep events: {len(sweep_events)}")
print(f"Matched events: {output['matched_id'].nunique()}")

print("\nRESULTS")

if not output.empty:

    summary = (
        output.groupby(["direction", "group", "horizon"])
        ["signed_return_points"]
        .agg(["count", "mean", "median"])
        .round(3)
    )

    print(summary)

print("\nSaved: data/cross_date_control_outcomes.csv")
print("Analysis complete.")
