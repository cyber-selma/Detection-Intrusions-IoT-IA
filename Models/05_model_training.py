"""05 - Application et évaluation des modèles (Decision Tree, Random Forest, SVM).
Usage :
  python Notebooks\\05_model_training.py              -> lance TOUS les modèles (binaire + multi-classe)
  python Notebooks\\05_model_training.py rf multi     -> un seul modèle / une seule tâche
  modèles : dt | rf | linsvm | rbfsvm      tâches : binary | multi
Les données viennent de 04_feature_scaling.py (train_scaled.csv / test_scaled.csv)."""
import sys, time, json
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "Dataset" / "Split"
OUT_T, OUT_M = ROOT / "Results" / "tables", ROOT / "Models"
OUT_T.mkdir(parents=True, exist_ok=True); OUT_M.mkdir(parents=True, exist_ok=True)

for f in ("train_scaled.csv", "test_scaled.csv"):
    if not (SPLIT / f).exists():
        sys.exit(f"{f} introuvable : lance d'abord  python Notebooks\\04_feature_scaling.py")

tr = pd.read_csv(SPLIT / "train_scaled.csv"); te = pd.read_csv(SPLIT / "test_scaled.csv")
DROP = ["Attack_type", "Label_Binary"]

def make_models():
    return {
        "dt": ("Decision Tree", DecisionTreeClassifier(class_weight="balanced", random_state=42)),
        "rf": ("Random Forest", RandomForestClassifier(n_estimators=100, class_weight="balanced",
                                                       n_jobs=-1, random_state=42)),
        "linsvm": ("Linear SVM (SGD, hinge)", SGDClassifier(loss="hinge", alpha=1e-4, class_weight="balanced",
                                                            max_iter=50, tol=1e-3, random_state=42)),
        "rbfsvm": ("SVM (RBF, 15k subsample)", SVC(kernel="rbf", class_weight="balanced", random_state=42)),
    }

def run(name, task):
    target = "Label_Binary" if task == "binary" else "Attack_type"
    label, model = make_models()[name]
    Xtr, ytr, Xte, yte = tr.drop(columns=DROP), tr[target], te.drop(columns=DROP), te[target]
    if name == "rbfsvm":  # SVM RBF trop lent sur ~94k lignes -> sous-échantillon stratifié
        idx = (tr.groupby("Attack_type", group_keys=False)
                 .apply(lambda g: g.sample(min(len(g), max(30, int(15000 * len(g) / len(tr)))), random_state=42))).index
        Xtr, ytr = Xtr.loc[idx], ytr.loc[idx]
    t0 = time.time(); model.fit(Xtr, ytr); t_fit = time.time() - t0
    t0 = time.time(); pred = model.predict(Xte); t_pred = time.time() - t0
    res = {"Model": label, "Task": task, "Train size": len(Xtr),
           "Accuracy": accuracy_score(yte, pred),
           "Precision (macro)": precision_score(yte, pred, average="macro", zero_division=0),
           "Recall (macro)": recall_score(yte, pred, average="macro", zero_division=0),
           "F1 (macro)": f1_score(yte, pred, average="macro", zero_division=0),
           "F1 (weighted)": f1_score(yte, pred, average="weighted", zero_division=0),
           "Train time (s)": round(t_fit, 2), "Predict time (s)": round(t_pred, 2)}
    (OUT_T / f"res_{name}_{task}.json").write_text(json.dumps(res))
    np.save(OUT_T / f"cm_{name}_{task}.npy", confusion_matrix(yte, pred))
    (OUT_T / f"report_{name}_{task}.txt").write_text(classification_report(yte, pred, zero_division=0, digits=4))
    joblib.dump(model, OUT_M / f"{name}_{task}.joblib", compress=3)
    print(f"[{label:26s} | {task:6s}] acc={res['Accuracy']:.4f}  F1-macro={res['F1 (macro)']:.4f}  train={t_fit:.1f}s")
    return res

if len(sys.argv) >= 3:
    combos = [(sys.argv[1], sys.argv[2])]
else:
    combos = [(m, t) for t in ("binary", "multi") for m in ("dt", "rf", "linsvm", "rbfsvm")]

for m, t in combos:
    run(m, t)

# Tableau de comparaison (tous les résultats disponibles)
rows = [json.loads(p.read_text()) for p in OUT_T.glob("res_*.json")]
df = pd.DataFrame(rows).sort_values(["Task", "F1 (macro)"], ascending=[True, False]).round(4)
df.to_csv(OUT_T / "model_comparison.csv", index=False)
print("\n", df[["Model", "Task", "Accuracy", "F1 (macro)", "Train time (s)"]].to_string(index=False))
