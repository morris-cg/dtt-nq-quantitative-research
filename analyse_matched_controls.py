
import pandas as pd
import numpy as np

# --------------------------------------------------
# SETTINGS
# --------------------------------------------------

HORIZONS = [5, 10, 15, 20]
RNG = np.random.default_rng(42)

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["date"] = df["datetime_et"].dt.date
df["time"] = df["datetime_et"].dt.strftime("%H:%M")

if "segment_id" not in df.columns:
    raise ValueError("segment_id is missing from the dataset")

df = df.sort_values("datetime_et").reset_index(drop=True)

matched_results = []
matched_id = 0

# --------------------------------------------------
# CHECK THAT A FUTURE WINDOW IS CONTINUOUS
# --------------------------------------------------

def get_future_window(day, timestamp, segment_id, horizon):

    future = day[
        day["datetime_et"] > timestamp
    ].sort_values("datetime_et").reset_index(drop=True)

    window = future.head(horizon)

    if len(window) != horizon:
        return None

    expected_times = pd.Series(
        pd.date_range(
            start=timestamp + pd.Timedelta(minutes=1),
            periods=horizon,
            freq="1min"
        )
    )

    actual_times = window["datetime_et"].reset_index(drop=True)

    if not actual_times.equals(expected_times):
        return None

    if not (window["segment_id"] == segment_id).all():
        return None

    return window


# --------------------------------------------------
# PROCESS EACH TRADING DATE
# --------------------------------------------------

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

    # ----------------------------------------------
    # IDENTIFY PRE-JUDAS SWING LEVELS
    # ----------------------------------------------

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

    # ----------------------------------------------
    # IDENTIFY ALL SWEEP MINUTES
    # ----------------------------------------------

    sweep_timestamps = set()
    events = []

    for _, candle in judas.iterrows():

        bearish_sweep = any(
            candle["high"] > level and candle["close"] < level
            for level in swing_highs
        )

        bullish_sweep = any(
            candle["low"] < level and candle["close"] > level
            for level in swing_lows
        )

        if bearish_sweep or bullish_sweep:
            sweep_timestamps.add(candle["datetime_et"])

    # ----------------------------------------------
    # RECORD FIRST SWEEP OF EACH DIRECTION
    # ----------------------------------------------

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
                    "timestamp": candle["datetime_et"],
                    "entry": candle["close"],
                    "segment_id": candle["segment_id"]
                })
                break

    # ----------------------------------------------
    # MATCH EACH EVENT WITH A NON-SWEEP CONTROL
    # ----------------------------------------------

    used_controls = set()

    for event in events:

        direction = event["direction"]
        event_time = event["timestamp"]
        event_segment = event["segment_id"]

        # Only use events with a complete 20-minute
        # continuous future window.
        event_window = get_future_window(
            day, event_time, event_segment, 20
        )

        if event_window is None:
            continue

        # Five-minute clock-time bucket.
        event_bucket = event_time.minute // 5

        candidates = judas[
            (judas["datetime_et"].dt.minute // 5 == event_bucket) &
            (~judas["datetime_et"].isin(sweep_timestamps))
        ]

        valid_controls = []

        for _, candidate in candidates.iterrows():

            control_time = candidate["datetime_et"]
            control_segment = candidate["segment_id"]

            # Do not reuse a control minute on the same date.
            if control_time in used_controls:
                continue

            # Ensure control has a complete 20-minute window.
            control_window = get_future_window(
                day, control_time, control_segment, 20
            )

            if control_window is not None:
                valid_controls.append(candidate)

        if len(valid_controls) == 0:
            continue

        # Select one control randomly and reproducibly.
        selected_index = RNG.integers(len(valid_controls))
        control = valid_controls[selected_index]

        control_time = control["datetime_et"]
        used_controls.add(control_time)

        matched_id += 1

        observations = [
            {
                "group": "sweep",
                "timestamp": event_time,
                "entry": event["entry"],
                "segment_id": event_segment
            },
            {
                "group": "control",
                "timestamp": control_time,
                "entry": control["close"],
                "segment_id": control["segment_id"]
            }
        ]

        # ------------------------------------------
        # CALCULATE FORWARD RETURNS
        # ------------------------------------------

        for observation in observations:

            for horizon in HORIZONS:

                window = get_future_window(
                    day,
                    observation["timestamp"],
                    observation["segment_id"],
                    horizon
                )

                if window is None:
                    continue

                final_close = window.iloc[-1]["close"]

                if direction == "bullish":
                    signed_return = final_close - observation["entry"]
                else:
                    signed_return = observation["entry"] - final_close

                matched_results.append({
                    "matched_id": matched_id,
                    "date": date,
                    "direction": direction,
                    "group": observation["group"],
                    "event_time": event_time,
                    "observation_time": observation["timestamp"],
                    "horizon": horizon,
                    "signed_return_points": signed_return
                })


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results = pd.DataFrame(matched_results)

if results.empty:
    raise ValueError("No matched observations were generated.")

results.to_csv(
    "data/matched_control_outcomes.csv",
    index=False
)

# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

print("MATCHED CONTROL ANALYSIS")
print("------------------------")

print(f"Matched events: {results['matched_id'].nunique():,}")
print(f"Total observations: {len(results):,}")

summary = results.groupby(
    ["direction", "group", "horizon"]
).agg(
    observations=("signed_return_points", "count"),
    mean_return=("signed_return_points", "mean"),
    median_return=("signed_return_points", "median"),
    win_rate=(
        "signed_return_points",
        lambda x: (x > 0).mean() * 100
    )
)

print("\nOUTCOME SUMMARY")
print("---------------")
print(summary.round(3).to_string())

print("\nSaved: data/matched_control_outcomes.csv")
