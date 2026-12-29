
import pandas as pd
import numpy as np

bars = pd.read_csv("data/NQ_1min_research.csv")
events = pd.read_csv("data/individual_swing_sweeps.csv")

bars["datetime_et"] = pd.to_datetime(bars["datetime_et"])
bars["date"] = bars["datetime_et"].dt.strftime("%Y-%m-%d")
bars["time"] = bars["datetime_et"].dt.strftime("%H:%M")

events["date"] = events["date"].astype(str)

# --------------------------------------------------
# BUILD LOOKUPS
# --------------------------------------------------

bar_lookup = {
    row.datetime_et: row
    for row in bars.itertuples(index=False)
}

sweep_timestamps = set()

for row in events.itertuples(index=False):

    if row.bearish_sweep == 1:
        sweep_timestamps.add((row.date, row.bearish_time))

    if row.bullish_sweep == 1:
        sweep_timestamps.add((row.date, row.bullish_time))


# --------------------------------------------------
# FORWARD RETURNS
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
# CACHE VALID RETURNS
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
# BUILD EVENTS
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
# WALK-FORWARD CONTROL ANALYSIS
# --------------------------------------------------

MIN_CONTROLS = 100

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

    historical_controls = []

    for row in events.itertuples(index=False):

        control_date = row.date

        # Only use dates strictly before the event.
        if control_date >= event_date:
            continue

        control_key = (control_date, event_time)

        # Exclude any minute with a detected sweep.
        if control_key in sweep_timestamps:
            continue

        control_returns = return_cache.get(control_key)

        if control_returns is None:
            continue

        historical_controls.append(control_returns)

    if len(historical_controls) < MIN_CONTROLS:
        continue

    for horizon in [5, 10, 15, 20]:

        average_control = np.mean([
            r[horizon] for r in historical_controls
        ])

        sweep_return = sign * sweep_returns[horizon]
        control_return = sign * average_control

        results.append({
            "event_date": event_date,
            "event_time": event_time,
            "direction": direction,
            "horizon": horizon,
            "sweep_return": sweep_return,
            "control_return": control_return,
            "difference": sweep_return - control_return,
            "control_count": len(historical_controls)
        })

    if event_number % 100 == 0:
        print(f"Processed events: {event_number}")


# --------------------------------------------------
# SAVE AND SUMMARISE
# --------------------------------------------------

output = pd.DataFrame(results)

output.to_csv(
    "data/walk_forward_control_outcomes.csv",
    index=False
)

print("\nWALK-FORWARD CONTROL ANALYSIS")
print("-----------------------------")

print(f"Original events: {len(sweep_events)}")
print(f"Matched event observations: {len(output)}")

if not output.empty:

    print("\nRESULTS")

    print(
        output.groupby(["direction", "horizon"])[
            ["sweep_return", "control_return",
             "difference", "control_count"]
        ].mean().round(3)
    )

    print("\nEVENT COUNTS")

    print(
        output.groupby("direction")["event_date"]
        .nunique()
    )

print("\nSaved: data/walk_forward_control_outcomes.csv")
print("Analysis complete.")
