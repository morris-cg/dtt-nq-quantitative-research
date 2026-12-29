import pandas as pd

df = pd.read_csv("data/NQ_1min.csv")
df["datetime_et"] = pd.to_datetime(df["datetime_et"])

targets = [
    pd.Timestamp("2026-12-29 01:25"),
    pd.Timestamp("2026-12-29 03:04")
]

for ts in targets:
    print(f"\n========== CONTEXT AROUND {ts} ==========")

    mask = df["datetime_et"].between(
        ts - pd.Timedelta(minutes=3),
        ts + pd.Timedelta(minutes=3)
    )

    print(
        df.loc[mask]
        .sort_values("datetime_et")
        .to_string(index=False)
    )