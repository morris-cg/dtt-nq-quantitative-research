print("HELLO! PYTHON IS WORKING")


import pandas as pd

# Load the first five rows of your NQ dataset
df = pd.read_csv("data/NQ_1min.csv", nrows=5)

print("\nCOLUMN NAMES:")
print(df.columns.tolist())

print("\nFIRST FIVE ROWS:")
print(df.to_string())

print("\nDATA TYPES:")
print(df.dtypes)
