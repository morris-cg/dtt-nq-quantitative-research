
import pandas as pd

df = pd.read_csv("data/matched_control_outcomes.csv")

print("COLUMNS")
print("-------")

print(df.columns.tolist())

print("\nFIRST FIVE ROWS")
print("---------------")

print(df.head().to_string())

print("\nDATA TYPES")
print("----------")

print(df.dtypes)

print("\nUNIQUE VALUES")
print("-------------")

for column in ["direction", "group", "horizon"]:
    if column in df.columns:
        print(f"\n{column}:")
        print(df[column].unique())
