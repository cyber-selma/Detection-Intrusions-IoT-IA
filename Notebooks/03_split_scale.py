import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ==================================================
# 1. تحديد مسارات المشروع
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "Dataset" / "clean_data.pkl.gz"

OUTPUT = ROOT / "Dataset" / "Split"
OUTPUT.mkdir(parents=True, exist_ok=True)

MODELS_DIR = ROOT / "Models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 50)
print("       DATASET SPLITTING")
print("=" * 50)


# ==================================================
# 2. تحميل البيانات المنظفة
# ==================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Clean dataset not found: {DATA_PATH}"
    )

df = pd.read_pickle(DATA_PATH, compression="gzip")

print("\nDataset loaded successfully!")
print("Original shape:", df.shape)


# ==================================================
# 3. تحديد Features و Targets
# ==================================================

X = df.drop(columns=["Attack_type", "Label_Binary"])

y_multi = df["Attack_type"]
y_binary = df["Label_Binary"]

print("\nFeatures shape:", X.shape)
print("Multiclass target shape:", y_multi.shape)
print("Binary target shape:", y_binary.shape)


# ==================================================
# 4. تقسيم البيانات 80% Training و20% Testing
# ==================================================

X_train, X_test, y_multi_train, y_multi_test, y_binary_train, y_binary_test = train_test_split(

    X,
    y_multi,
    y_binary,

    test_size=0.20,

    random_state=42,

    stratify=y_multi
)

print("\nDataset divided successfully!")

print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==================================================
# 5. Feature Selection باستعمال Training فقط
# ==================================================

print("\nChecking correlated features...")

corr = X_train.corr(numeric_only=True).abs()

upper = corr.where(
    np.triu(
        np.ones(corr.shape),
        k=1
    ).astype(bool)
)

to_drop = [
    column
    for column in upper.columns
    if (upper[column] > 0.95).any()
]

# نحذف نفس الأعمدة من Training و Testing
X_train = X_train.drop(columns=to_drop)
X_test = X_test.drop(columns=to_drop)

print("Correlated features removed:", len(to_drop))
print("Remaining features:", X_train.shape[1])


# ==================================================
# 5b. Scaling: fit on TRAIN only, saved for the models that need it
# ==================================================

scaler = StandardScaler()
scaler.fit(X_train)
joblib.dump(scaler, MODELS_DIR / "scaler.joblib")

check = pd.DataFrame(scaler.transform(X_train), columns=X_train.columns)
print("\nScaler fitted on training data only and saved in Models/scaler.joblib")
print("Check (first 3 features, scaled train):")
print(check.iloc[:, :3].agg(["mean", "std"]).round(3).to_string())


# ==================================================
# 6. إنشاء Training Dataset
# ==================================================

train_data = X_train.copy()

train_data["Attack_type"] = y_multi_train
train_data["Label_Binary"] = y_binary_train


# ==================================================
# 7. إنشاء Testing Dataset
# ==================================================

test_data = X_test.copy()

test_data["Attack_type"] = y_multi_test
test_data["Label_Binary"] = y_binary_test


# ==================================================
# 8. حفظ الملفات بصيغة CSV
# ==================================================

train_path = OUTPUT / "train.csv"
test_path = OUTPUT / "test.csv"

train_data.to_csv(train_path, index=False)
test_data.to_csv(test_path, index=False)


# ==================================================
# 9. عرض توزيع الفئات
# ==================================================

print("\n--- MULTICLASS DISTRIBUTION ---")

print("\nTraining:")
print(y_multi_train.value_counts())

print("\nTesting:")
print(y_multi_test.value_counts())


print("\n--- BINARY DISTRIBUTION ---")

print("\nTraining:")
print(y_binary_train.value_counts())

print("\nTesting:")
print(y_binary_test.value_counts())


# ==================================================
# 10. عرض النتائج النهائية
# ==================================================

print("\n" + "=" * 50)
print("             FINAL RESULTS")
print("=" * 50)

print("\nTraining file:", train_path)
print("Training shape:", train_data.shape)

print("\nTesting file:", test_path)
print("Testing shape:", test_data.shape)

print("\nTotal samples:", len(train_data) + len(test_data))

print("\nFiles saved successfully!")

print("=" * 50)