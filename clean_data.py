
import pandas as pd

# ── LOAD DATA ─────────────────────────────────────────────

df = pd.read_csv("data/NQ_1min.csv")

df["datetime_et"] = pd.to_datetime(df["datetime_et"])

df = df.sort_values("datetime_et").reset_index(drop=True)

print("Original observations:", len(df))

# ── INVESTIGATE DUPLICATES ────────────────────────────────

duplicate_mask = df["datetime_et"].duplicated(keep=False)

duplicates = df[duplicate_mask]

duplicate_groups = duplicates.groupby("datetime_et")

cleaned_groups = []
unresolved = []

for timestamp, group in duplicate_groups:
    positive_volume = group[group["volume"] > 0]

    if len(positive_volume) == 1:
        # Keep the single record with positive volume
        cleaned_groups.append(positive_volume)

    elif len(positive_volume) == 0:
        # No positive-volume records: check for one non-flat OHLC bar
        non_flat = group[
            (group["open"] != group["high"]) |
            (group["open"] != group["low"]) |
            (group["open"] != group["close"])
        ]

        if len(non_flat) == 1:
            # Retain the only record with actual price movement
            cleaned_groups.append(non_flat)
            print(
                f"Retained non-flat zero-volume bar: {timestamp}"
            )
        else:
            unresolved.append(timestamp)

    else:
        # Multiple positive-volume records: do not guess
        unresolved.append(timestamp)

# ── REMOVE RESOLVED DUPLICATES ────────────────────────────

# Keep all timestamps that are not duplicated
unique_rows = df[~duplicate_mask].copy()

# Add back the selected records from duplicate groups
selected_rows = pd.concat(cleaned_groups) if cleaned_groups else pd.DataFrame()

clean = pd.concat(
    [unique_rows, selected_rows],
    ignore_index=True
)

clean = clean.sort_values("datetime_et").reset_index(drop=True)

# ── INSPECT UNRESOLVED RECORDS ────────────────────────────

print("\nUNRESOLVED RECORD DETAILS:")

for timestamp in unresolved:
    print("\nTimestamp:", timestamp)

    print(
        df[df["datetime_et"] == timestamp].to_string(index=False)
    )

# ── REPORT ────────────────────────────────────────────────

print("\n========== CLEANING REPORT ==========")

print("Original observations:", len(df))
print("Cleaned observations:", len(clean))
print("Duplicate timestamps:", len(duplicate_groups))
print("Unresolved timestamps:", len(unresolved))

print("\nRemaining duplicate timestamps:",
      clean["datetime_et"].duplicated().sum())

print("\nUnresolved timestamps:")
for timestamp in unresolved:
    print(timestamp)

# ── SAVE CLEANED DATA ─────────────────────────────────────

if len(unresolved) == 0 and clean["datetime_et"].duplicated().sum() == 0:

    clean.to_csv("data/NQ_1min_clean.csv", index=False)

    print("\nClean dataset saved successfully!")

else:
    print("\nDataset NOT saved. Investigate unresolved timestamps first.")

print("\n========== END ==========")
