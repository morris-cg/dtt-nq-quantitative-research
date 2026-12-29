
import pandas as pd

files = [
    "data/sweep_sequence_details.csv",
    "data/sweep_sequence_second_sweep_outcomes.csv",
    "data/individual_swing_sweeps.csv",
    "data/NQ_1min_research.csv"
]

for file in files:
    df = pd.read_csv(file, nrows=5)

    print("\n" + "=" * 60)
    print("FILE:", file)
    print("COLUMNS:", df.columns.tolist())
    print(df.head(2).to_string(index=False))
