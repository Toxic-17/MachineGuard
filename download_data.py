from pathlib import Path
import pandas as pd
from ucimlrepo import fetch_ucirepo

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading UCI AI4I 2020 Predictive Maintenance dataset...")
dataset = fetch_ucirepo(id=601)

features = dataset.data.features
targets = dataset.data.targets
df = pd.concat([features, targets], axis=1)

output_path = DATA_DIR / "ai4i2020.csv"
df.to_csv(output_path, index=False)

print(f"Saved {len(df):,} rows and {len(df.columns)} columns to:")
print(output_path)
print("\nColumns:")
print(df.columns.tolist())
print("\nMachine failure counts:")
print(df["Machine failure"].value_counts())
