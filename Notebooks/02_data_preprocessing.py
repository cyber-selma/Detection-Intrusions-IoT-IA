import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "Results" / "tables"
FIG = ROOT / "Results" / "figures"
TAB.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

TARGET = "Attack_type"
INDEX_COL = "Unnamed: 0"
NORMAL_CLASSES = ["Thing_Speak", "MQTT_Publish", "Wipro_bulb"]
SAVE_CSV = False   # True = also save a clean CSV (about 50 MB)

raw = pd.read_csv(ROOT / "Dataset" / "rt-iot2022.csv")


# ---------- helper functions ----------
def n_inf(d):
    num = d.select_dtypes(include=np.number)
    return int(np.isinf(num).sum().sum())

def constant_cols(d):
    return [c for c in d.columns if d[c].nunique() == 1]

def redundant_cols(d, cols, thr=0.95):
    corr = d[cols].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    return [c for c in upper.columns if (upper[c] > thr).any()]


# ================= BEFORE CLEANING =================
num_raw = raw.select_dtypes(include=np.number).columns.tolist()
const_raw = constant_cols(raw)
dup_raw = int(raw.duplicated().sum())
dup_hidden = int(raw.drop(columns=[INDEX_COL]).duplicated().sum())
feat_for_corr = [c for c in num_raw if c != INDEX_COL and c not in const_raw]
red_raw = redundant_cols(raw, feat_for_corr)
mem_raw = raw.memory_usage(deep=True).sum() / 1024**2

print("=" * 50)
print("DATA PREPROCESSING")
print("=" * 50)
print("Original shape:", raw.shape)

# ================= CLEANING =================
# 1. Drop the row index and the constant columns
df = raw.drop(columns=[INDEX_COL] + const_raw)

# 2. Infinite values -> NaN -> removed
numc = df.select_dtypes(include=np.number).columns
df[numc] = df[numc].replace([np.inf, -np.inf], np.nan)
df = df.dropna()

# 3. Duplicates (checked after removing the index)
rows_before_dup = len(df)
df = df.drop_duplicates().reset_index(drop=True)
removed_dup = rows_before_dup - len(df)
print(f"Removed duplicates: {removed_dup} | Remaining rows: {len(df)}")

# class counts after removing duplicates (readable names)
cls_after = df[TARGET].value_counts()

# 4. Binary label (1 = Attack, 0 = Normal)
df["Label_Binary"] = (~df[TARGET].isin(NORMAL_CLASSES)).astype(int)

# 5. Redundant features
red = redundant_cols(df, [c for c in df.select_dtypes(include=np.number).columns
                          if c != "Label_Binary"])
df = df.drop(columns=red)

# 6. Encoding
df = pd.get_dummies(df, columns=["proto", "service"], dtype=int)
classes = sorted(df[TARGET].unique())
mapping = {name: i for i, name in enumerate(classes)}
df[TARGET] = df[TARGET].map(mapping)
pd.Series(mapping, name="code").to_csv(TAB / "label_mapping.csv")

# 7. Save (NO scaling here: scaling is done after the train/test split)
labels = [TARGET, "Label_Binary"]
feat_cols = [c for c in df.columns if c not in labels]
df[feat_cols] = df[feat_cols].astype("float32")
df.to_pickle(ROOT / "Dataset" / "clean_data.pkl.gz", compression="gzip")
if SAVE_CSV:
    df.to_csv(ROOT / "Dataset" / "rt-iot2022_clean.csv", index=False)

# ================= AFTER CLEANING =================
red_after = redundant_cols(df, feat_cols)
mem_after = df.memory_usage(deep=True).sum() / 1024**2

# ---------- Table 1: global comparison ----------
table1 = pd.DataFrame([
    ["Records (rows)", f"{len(raw):,}", f"{len(df):,}",
     f"{removed_dup} duplicate rows removed"],
    ["Columns", raw.shape[1], df.shape[1],
     "Features + 2 label columns after cleaning"],
    ["Input features", raw.shape[1] - 1, len(feat_cols),
     "Index/constant/redundant dropped; proto & service one-hot encoded"],
    ["Numeric columns", len(num_raw), df.shape[1],
     "All columns are numeric after encoding"],
    ["Text columns", raw.shape[1] - len(num_raw), 0,
     "proto, service, Attack_type encoded"],
    ["Row-index column (Unnamed: 0)", "Yes", "No", "Removed (data leakage risk)"],
    ["Constant columns", len(const_raw), 0, ", ".join(const_raw) or "-"],
    ["Redundant features (|corr| > 0.95)", len(red_raw), len(red_after),
     f"{len(red)} dropped"],
    ["Missing values", int(raw.isnull().sum().sum()), int(df.isnull().sum().sum()),
     "None found"],
    ["Infinite values", n_inf(raw), n_inf(df), "None found"],
    ["Duplicates (raw file)", dup_raw, 0, "Index column hides the real duplicates"],
    ["Duplicates (ignoring the index)", dup_hidden, 0, "Real duplicates removed"],
    ["Classes (Attack_type)", raw[TARGET].nunique(), df[TARGET].nunique(),
     "Same 12 classes kept"],
    ["Memory (MB)", f"{mem_raw:.1f}", f"{mem_after:.1f}", "float32 + fewer columns"],
], columns=["Characteristic", "Before cleaning", "After cleaning", "Action"])

# ---------- Table 2: multi-class comparison ----------
cls_before = raw[TARGET].value_counts()
table2 = pd.DataFrame({
    "Before": cls_before,
    "After": cls_after.reindex(cls_before.index).fillna(0).astype(int),
})
table2["Removed"] = table2["Before"] - table2["After"]
table2["% before"] = (table2["Before"] / table2["Before"].sum() * 100).round(2)
table2["% after"] = (table2["After"] / table2["After"].sum() * 100).round(2)
table2.index.name = "Attack_type"

# ---------- Table 3: binary comparison ----------
bin_before = raw[TARGET].isin(NORMAL_CLASSES).map({True: "Normal", False: "Attack"}).value_counts()
bin_after = df["Label_Binary"].map({0: "Normal", 1: "Attack"}).value_counts()
table3 = pd.DataFrame({"Before": bin_before, "After": bin_after})
table3["% before"] = (table3["Before"] / table3["Before"].sum() * 100).round(2)
table3["% after"] = (table3["After"] / table3["After"].sum() * 100).round(2)
table3.index.name = "Binary class"

# ---------- Save + print ----------
table1.to_csv(TAB / "comparison_before_after.csv", index=False)
table2.to_csv(TAB / "comparison_classes_multiclass.csv")
table3.to_csv(TAB / "comparison_classes_binary.csv")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)
pd.set_option("display.max_colwidth", 70)
print("\n=== TABLE 1: Dataset before vs after cleaning ===")
print(table1.to_string(index=False))
print("\n=== TABLE 2: Multi-class distribution ===")
print(table2.to_string())
print("\n=== TABLE 3: Binary distribution ===")
print(table3.to_string())

# ---------- Table 1 as an image (ready for the report) ----------
fig, ax = plt.subplots(figsize=(13, 0.5 * (len(table1) + 2)))
ax.axis("off")
tb = ax.table(cellText=table1.values, colLabels=table1.columns,
              loc="center", cellLoc="left")
tb.auto_set_font_size(False)
tb.set_fontsize(9)
tb.auto_set_column_width(col=list(range(4)))
tb.scale(1, 1.5)
for j in range(4):
    tb[0, j].set_facecolor("#d9e2f3")
    tb[0, j].set_text_props(weight="bold")
plt.title("RT-IoT2022: dataset before vs after cleaning", pad=10)
plt.savefig(FIG / "table_before_after.png", dpi=300, bbox_inches="tight")
plt.close()

# ---------- Class distribution chart before vs after ----------
x = np.arange(len(table2))
plt.figure(figsize=(13, 6))
plt.bar(x - 0.2, table2["Before"], 0.4, label="Before cleaning")
plt.bar(x + 0.2, table2["After"], 0.4, label="After cleaning")
plt.yscale("log")
plt.xticks(x, table2.index, rotation=45, ha="right")
plt.ylabel("Number of records (log scale)")
plt.title("Class distribution before vs after cleaning")
plt.legend()
plt.tight_layout()
plt.savefig(FIG / "classes_before_after.png", dpi=300)
plt.close()

print("\nSaved: Dataset/clean_data.pkl.gz, Results/tables/*.csv, Results/figures/*.png")