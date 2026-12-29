
import pandas as pd
import numpy as np

df = pd.read_csv("data/matched_control_outcomes.csv")

df["event_time"] = pd.to_datetime(df["event_time"])
df["observation_time"] = pd.to_datetime(df["observation_time"])

controls = df[
    (df["group"] == "control") &
    (df["horizon"] == 20)
].copy()

controls["time_offset_minutes"] = (
    controls["observation_time"] - controls["event_time"]
).dt.total_seconds() / 60

print("CONTROL MATCHING AUDIT")
print("----------------------")

print(f"Matched controls: {len(controls)}")

print("\nCONTROL TIME OFFSETS")
print("--------------------")

print(
    controls["time_offset_minutes"]
    .describe()
    .round(2)
)

print("\nCONTROL BEFORE/AFTER EVENT")
print("--------------------------")

print(
    f"Before sweep: "
    f"{(controls['time_offset_minutes'] < 0).sum()}"
)

print(
    f"Same timestamp: "
    f"{(controls['time_offset_minutes'] == 0).sum()}"
)

print(
    f"After sweep: "
    f"{(controls['time_offset_minutes'] > 0).sum()}"
)

print("\nTIME OFFSET DISTRIBUTION")
print("------------------------")

print(
    controls["time_offset_minutes"]
    .value_counts()
    .sort_index()
    .to_string()
)

print("\nDIRECTIONAL BREAKDOWN")
print("---------------------")

print(
    controls.groupby("direction")[
        "time_offset_minutes"
    ].agg(["count", "mean", "median", "min", "max"])
    .round(2)
)

print("\nAudit complete.")
