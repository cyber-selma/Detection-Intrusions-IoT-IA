import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Paths relative to the project root (works on any computer)
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "Dataset" / "rt-iot2022.csv"
RESULTS_DIR = BASE_DIR / "Results"
RESULTS_DIR.mkdir(exist_ok=True)

# Load the dataset
df = pd.read_csv(CSV_PATH, index_col=0)

print("=" * 50)
print("RT-IoT2022 - DATASET PRESENTATION")
print("=" * 50)

# Dimensions
print("\n1. Dimensions:")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

# Types
print("\n2. Data types:")
print(df.dtypes.value_counts())

# Missing values
print("\n3. Missing values:")
print(df.isnull().sum().sum())

# Duplicates
print("\n4. Duplicate rows:")
print(df.duplicated().sum())

# Target classes
print("\n5. Attack types:")
print(df["Attack_type"].value_counts())

# Class percentages
print("\n6. Class percentages:")
print(df["Attack_type"].value_counts(normalize=True) * 100)

print("\nAnalysis completed!")

# Chart: class distribution
plt.figure(figsize=(12, 6))
df["Attack_type"].value_counts().plot(kind="bar")

plt.title("RT-IoT2022 - Class Distribution")
plt.xlabel("Attack Type")
plt.ylabel("Number of Records")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

# Save for the report, then display
plt.savefig(RESULTS_DIR / "class_distribution.png", dpi=300)
plt.show()