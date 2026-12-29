
import pandas as pd

df = pd.read_csv("data/individual_swing_sweeps.csv")

print("COLUMNS")
print("-------")
print(df.columns.tolist())

print("\nFIRST TEN ROWS")
print("--------------")
print(df.head(10).to_string())

print("\nDATA TYPES")
print("----------")
print(df.dtypes)

print("\nROW COUNT")
print("---------")
print(len(df))

print("\nDIRECTION COUNTS")
print("----------------")
if "direction" in df.columns:
    print(df["direction"].value_counts())
