"""
DTT (Digital Time Theory) Backtest
====================================
Tests whether DTT time windows show statistically significant
directional bias vs random non-DTT windows on NQ futures.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.lines as mlines
from matplotlib.patches import Patch
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# ── PARAMETERS ───────────────────────────────────────────────────────────────
FORWARD_MINUTES = 30
ANNUAL_VOL = 0.22
ANNUAL_DRIFT = 0.18
TRADING_DAYS    = 504

DTT_WINDOWS = {
    "NY 09:30 Judas Open"   : {"time": "09:30", "session": "NY"},
    "NY 09:47 Judas Inner"  : {"time": "09:47", "session": "NY"},
    "NY 09:53 Judas Root"   : {"time": "09:53", "session": "NY"},
    "NY 10:02 Judas Inner2" : {"time": "10:02", "session": "NY"},
    "NY 10:34 Model11 Root" : {"time": "10:34", "session": "NY"},
    "NY 10:44 Model11 Inner": {"time": "10:44", "session": "NY"},
    "NY 11:10 Model110 Root": {"time": "11:10", "session": "NY"},
    "NY 12:02 Model1001 Root": {"time": "12:02", "session": "NY"},
    "NY 13:30 Model111 Root": {"time": "13:30", "session": "NY"},
    "LN 03:12 Turncoat Root": {"time": "03:12", "session": "London"},
    "LN 04:10 Bishop Root"  : {"time": "04:10", "session": "London"},
    "LN 06:58 BigBen Root"  : {"time": "06:58", "session": "London"},
    "LN 08:15 BigBen Inner" : {"time": "08:15", "session": "London"},
    "AS 18:13 Damasu Root"  : {"time": "18:13", "session": "Asia"},
    "AS 19:37 Osaka Root"   : {"time": "19:37", "session": "Asia"},
    "AS 21:44 Kyoto Root"   : {"time": "21:44", "session": "Asia"},
}

# ── GENERATE FULL 24H SYNTHETIC DATA ─────────────────────────────────────────
print("Generating synthetic 24h NQ data for 2 years...")
sig_per_min = ANNUAL_VOL / np.sqrt(252 * 1440)
mu_per_min  = ANNUAL_DRIFT / (252 * 1440)

records = []
price = 16000.0
base_dates = pd.bdate_range("2023-01-03", periods=TRADING_DAYS, freq="B")

for day in base_dates:
    for minute in range(1440):
        h, m = divmod(minute, 60)
        if (9*60+30 <= minute <= 16*60) or (3*60 <= minute <= 9*60+30):
            vol_mult = 1.3
        elif 18*60 <= minute <= 23*60:
            vol_mult = 0.7
        else:
            vol_mult = 0.5

        ret   = mu_per_min + sig_per_min * vol_mult * np.random.randn()
        open_ = price
        close = price * (1 + ret)
        records.append({
            "datetime": day + pd.Timedelta(minutes=minute),
            "open": open_,
            "close": close,
        })
        price = close

df = pd.DataFrame(records).set_index("datetime")

future_price = df ["close"].shift(-FORWARD_MINUTES)
df["fwd_return"] = future_price / df["close"] - 1
print(f"  {len(df):,} 1-minute bars generated")

# ── RANDOM BASELINE ───────────────────────────────────────────────────────────
dtt_times = {v["time"] for v in DTT_WINDOWS.values()}
mask = ~df.index.map(lambda x: f"{x.hour:02d}:{x.minute:02d}" in dtt_times)
random_rets = df[mask].dropna(subset=["fwd_return"])["fwd_return"].sample(400, random_state=1).values
random_wr   = (random_rets > 0).mean()
random_mean = random_rets.mean() * 100

# ── BACKTEST ──────────────────────────────────────────────────────────────────
print("Running backtest across all DTT windows...")


# ── BACKTEST: OBSERVED PRICE MOVEMENTS ───────────────────────────────────────

def get_window_returns(df, time_str):
    results = []

    for day, grp in df.groupby(df.index.date):

        h, m = map(int, time_str.split(":"))

        ts = pd.Timestamp(str(day)) + pd.Timedelta(
            hours=h, minutes=m
        )

        if ts not in grp.index:
            continue

        actual_return = grp.loc[ts, "fwd_return"]

        if pd.notna(actual_return):
            results.append(actual_return)

    return np.array(results)


results = []
window_rets = {}

for name, params in DTT_WINDOWS.items():

    rets = get_window_returns(df, params["time"])

    if len(rets) < 30:
        continue

    # Actual observed directional accuracy
    win_rate = (rets > 0).mean()

    # Actual average forward return
    mean_return = rets.mean() * 100

    # Test whether average return differs from zero
    t_stat, p_value = stats.ttest_1samp(rets, 0)

    results.append({
        "Window": name,
        "Session": params["session"],
        "N": len(rets),
        "WinRate": win_rate,
        "MeanRet": mean_return,
        "tstat": t_stat,
        "pval": p_value
    })

    window_rets[name] = rets


rdf = pd.DataFrame(results).sort_values(
    "WinRate", ascending=False
)

print("\nDTT OBSERVED PRICE MOVEMENTS")
print(rdf.to_string(index=False))


# ── PRINT TABLE ───────────────────────────────────────────────────────────────
print("\nDTT RESULTS")
print("-" * 80)

for _, r in rdf.iterrows():
    print(
        f"{r['Window']:<25} "
        f"{r['Session']:<12} "
        f"N={r['N']:<5} "
        f"Win Rate={r['WinRate']:.2%} "
        f"Mean Return={r['MeanRet']:.4f}% "
        f"p-value={r['pval']:.4f}"
    )