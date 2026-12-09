"""04 - Feature scaling (StandardScaler, fit sur le TRAIN uniquement -> pas de fuite de données).
Les colonnes binaires (one-hot / flags 0-1) ne sont pas mises à l'échelle."""
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.preprocessing import StandardScaler
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
SPLIT, FIG, TAB = ROOT/"Dataset"/"Split", ROOT/"Results"/"figures", ROOT/"Results"/"tables"
(ROOT/"Models").mkdir(exist_ok=True)

tr, te = pd.read_csv(SPLIT/"train.csv"), pd.read_csv(SPLIT/"test.csv")
labels = ["Attack_type", "Label_Binary"]
feats = [c for c in tr.columns if c not in labels]
binary = [c for c in feats if set(tr[c].unique()) <= {0, 1}]
cont = [c for c in feats if c not in binary]
print(f"{len(feats)} features : {len(cont)} continues (scalées) + {len(binary)} binaires (inchangées)")

scaler = StandardScaler().fit(tr[cont])               # fit sur le train seulement
tr_s, te_s = tr.copy(), te.copy()
tr_s[cont] = scaler.transform(tr[cont]).astype("float32")
te_s[cont] = scaler.transform(te[cont]).astype("float32")
tr_s.to_csv(SPLIT/"train_scaled.csv", index=False); te_s.to_csv(SPLIT/"test_scaled.csv", index=False)
joblib.dump({"scaler": scaler, "continuous": cont, "binary": binary}, ROOT/"Models"/"scaler.joblib")

# Tableau avant/après
def desc(d): return d[cont].agg(["mean", "std", "min", "max"]).T
b, a = desc(tr), desc(tr_s)
t = pd.concat({"Before": b, "After": a}, axis=1).round(3)
t.to_csv(TAB/"scaling_stats.csv")
summ = pd.DataFrame({"Metric": ["Max |mean|", "Median std", "Max range (max-min)"],
    "Before": [b["mean"].abs().max(), b["std"].median(), (b["max"]-b["min"]).max()],
    "After":  [a["mean"].abs().max(), a["std"].median(), (a["max"]-a["min"]).max()]}).round(3)
summ.to_csv(TAB/"scaling_summary.csv", index=False); print(summ.to_string(index=False))

# Figure avant / après (échelle log de l'écart-type par feature)
fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
order = b["std"].sort_values().index
ax[0].barh(range(len(order)), b.loc[order, "std"], color="#b03a48"); ax[0].set_xscale("log")
ax[0].set_title("AVANT — écart-type par feature (échelle log)", fontweight="bold")
ax[1].barh(range(len(order)), a.loc[order, "std"], color="#2e8b57"); ax[1].set_xlim(0, 1.3)
ax[1].set_title("APRÈS — écart-type par feature (StandardScaler)", fontweight="bold")
for x in ax: x.set_yticks([]); x.set_ylabel(f"{len(cont)} features continues"); x.spines[["top","right"]].set_visible(False)
fig.suptitle("Feature scaling — RT-IoT2022 (fit sur le train uniquement)", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(FIG/"feature_scaling_before_after.png", dpi=170)