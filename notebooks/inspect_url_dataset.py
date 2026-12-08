
import pandas as pd

df = pd.read_csv("datasets/url/phishing_url.csv")

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nFirst 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nTarget Column Candidates:")
for col in df.columns:
    if "label" in col.lower() or "class" in col.lower():
        print(col, df[col].value_counts())
