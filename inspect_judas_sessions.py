import pandas as pd

df = pd.read_csv("data/NQ_1min_research.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])
df["calendar_date"] = df["datetime_et"].dt.date

# Extract New York morning observations
ny = df[
    (df["datetime_et"].dt.hour == 9) |
    ((df["datetime_et"].dt.hour == 10) &
     (df["datetime_et"].dt.minute <= 30))
].copy()

ny = ny[
    (ny["datetime_et"].dt.hour == 9) &
    (ny["datetime_et"].dt.minute >= 30)
    |
    (ny["datetime_et"].dt.hour == 10)
]

# Count observations per calendar date
coverage = ny.groupby("calendar_date").size()

print("NEW YORK SESSION COVERAGE")
print("-------------------------")
print(f"Trading dates with NY data: {len(coverage):,}")
print(f"Dates with all 61 minutes: {(coverage == 61).sum():,}")
print(f"Dates with incomplete windows: {(coverage != 61).sum():,}")

print("\nCOVERAGE DISTRIBUTION")
print(coverage.value_counts().sort_index().to_string())

# Select first date with complete coverage
complete_dates = coverage[coverage == 61].index

if len(complete_dates) == 0:
    print("\nNo complete NY morning windows found.")
    raise SystemExit

sample_date = complete_dates[0]

sample = ny[ny["calendar_date"] == sample_date].copy()

print(f"\nSAMPLE DATE: {sample_date}")
print("-------------------------")

# Important DTT timestamps
important_times = [
    "09:53",
    "09:55",
    "10:02",
    "10:07",
    "10:12",
    "10:20"
]

sample["clock_time"] = sample["datetime_et"].dt.strftime("%H:%M")

print("\nIMPORTANT CANDLES")
print("-----------------")

print(
    sample[sample["clock_time"].isin(important_times)]
    [["datetime_et", "open", "high", "low", "close", "volume"]]
    .to_string(index=False)
)

print("\nFULL 09:50–10:25 WINDOW")
print("-----------------------")

window = sample[
    (sample["clock_time"] >= "09:50") &
    (sample["clock_time"] <= "10:25")
]

print(
    window[["datetime_et", "open", "high", "low", "close", "volume"]]
    .to_string(index=False)
)