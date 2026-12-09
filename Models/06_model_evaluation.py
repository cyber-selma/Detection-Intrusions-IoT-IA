"""06 - Évaluation détaillée des modèles (section 2.4 du rapport).
Pour chaque modèle : matrice de confusion, Precision / Recall / F1 par classe,
classes bien détectées vs classes confondues, et analyse binaire (FPR / FNR)."""
from pathlib import Path
import numpy as np, pandas as pd, joblib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support,
                             accuracy_score, matthews_corrcoef)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "Results" / "evaluation"; OUT.mkdir(parents=True, exist_ok=True)
te = pd.read_csv(ROOT / "Dataset" / "Split" / "test_scaled.csv")
lab = pd.read_csv(ROOT / "Results" / "tables" / "label_mapping.csv", index_col=0)["code"]
names = {v: k for k, v in lab.items()}
classes = sorted(names)
short = {c: names[c].replace("Metasploit_Brute_Force_SSH", "Brute_Force_SSH").replace("NMAP_", "N_")
         .replace("ARP_poisioning", "ARP_poison") for c in classes}
X = te.drop(columns=["Attack_type", "Label_Binary"])
MODELS = {"rf": "Random Forest", "dt": "Decision Tree", "rbfsvm": "SVM (RBF)", "linsvm": "SVM linéaire"}
COL = {"rf": "Blues", "dt": "Greens", "rbfsvm": "Oranges", "linsvm": "Reds"}
plt.rcParams.update({"font.size": 9})

# --------------------------------------------------------------- multi-classe
y = te["Attack_type"]; preds, rows, conf_rows = {}, [], []
for k, label in MODELS.items():
    p = joblib.load(ROOT / "Models" / f"{k}_multi.joblib").predict(X); preds[k] = p
    pr, rc, f1, sup = precision_recall_fscore_support(y, p, labels=classes, zero_division=0)
    for c, a, b, d, s in zip(classes, pr, rc, f1, sup):
        rows.append({"Model": label, "Class": names[c], "Precision": a, "Recall": b, "F1": d, "Support": s})
    cm = confusion_matrix(y, p, labels=classes)
    off = [(cm[i, j], names[classes[i]], names[classes[j]]) for i in range(len(classes))
           for j in range(len(classes)) if i != j and cm[i, j] > 0]
    for n, a, b in sorted(off, reverse=True)[:8]:
        conf_rows.append({"Model": label, "True class": a, "Predicted as": b, "Count": n,
                          "% of true class": round(100 * n / cm[classes.index(lab[a])].sum(), 2)})
    # figure individuelle : % par ligne (recall) + effectifs
    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    cmn = cm / cm.sum(1, keepdims=True)
    im = ax.imshow(cmn, cmap=COL[k], vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            if cm[i, j]:
                ax.text(j, i, f"{cm[i,j]}", ha="center", va="center", fontsize=8,
                        color="white" if cmn[i, j] > .55 else "black", fontweight="bold" if i == j else None)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels([short[c] for c in classes], rotation=45, ha="right"); ax.set_yticklabels([short[c] for c in classes])
    ax.set_xlabel("Classe prédite"); ax.set_ylabel("Classe réelle")
    ax.set_title(f"Matrice de confusion — {label} (multi-classe)\nCouleur = % de la classe réelle ; nombre = flux", fontweight="bold")
    fig.colorbar(im, fraction=.04, label="Part de la classe réelle"); plt.tight_layout()
    plt.savefig(OUT / f"cm_{k}_multi.png", dpi=170); plt.close()

pc = pd.DataFrame(rows); pc.round(4).to_csv(OUT / "per_class_metrics.csv", index=False)
pd.DataFrame(conf_rows).to_csv(OUT / "top_confusions.csv", index=False)

# heatmaps F1 et Recall classes x modèles
fig, ax = plt.subplots(1, 3, figsize=(15, 5.8), sharey=True)
order = [MODELS[k] for k in MODELS]
for a, m in zip(ax, ["Precision", "Recall", "F1"]):
    t = pc.pivot(index="Class", columns="Model", values=m).loc[[names[c] for c in classes], order]
    im = a.imshow(t.values, cmap="RdYlGn", vmin=0.4, vmax=1, aspect="auto")
    for i in range(t.shape[0]):
        for j in range(t.shape[1]): a.text(j, i, f"{t.values[i,j]*100:.0f}", ha="center", va="center", fontsize=8)
    a.set_xticks(range(len(order))); a.set_xticklabels(order, rotation=30, ha="right")
    a.set_yticks(range(len(classes))); a.set_yticklabels([names[c] for c in classes]); a.set_title(m, fontweight="bold")
fig.suptitle("Performances par type d'attaque (%) — jeu de test", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "per_class_heatmaps.png", dpi=170); plt.close()

# ------------------------------------------------------------------ binaire
yb = te["Label_Binary"]; pos = yb.value_counts().idxmax()          # classe majoritaire = Attack
brow = []; fig, ax = plt.subplots(1, 4, figsize=(16, 4.2))
for a, (k, label) in zip(ax, MODELS.items()):
    p = joblib.load(ROOT / "Models" / f"{k}_binary.joblib").predict(X)
    tn, fp, fn, tp = confusion_matrix(yb == pos, p == pos).ravel()
    brow.append({"Model": label, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
                 "Accuracy": (tp+tn)/(tp+tn+fp+fn), "Precision": tp/(tp+fp), "Recall (DR)": tp/(tp+fn),
                 "F1": 2*tp/(2*tp+fp+fn), "FPR (fausses alertes)": fp/(fp+tn), "FNR (attaques ratées)": fn/(fn+tp),
                 "MCC": matthews_corrcoef(yb == pos, p == pos)})
    m = np.array([[tn, fp], [fn, tp]]); a.imshow(m / m.sum(1, keepdims=True), cmap=COL[k], vmin=0, vmax=1)
    for i in range(2):
        for j in range(2): a.text(j, i, f"{m[i,j]}", ha="center", va="center", fontsize=13, fontweight="bold",
                                  color="white" if m[i, j]/m[i].sum() > .55 else "black")
    a.set_xticks([0, 1]); a.set_xticklabels(["Normal", "Attack"]); a.set_yticks([0, 1]); a.set_yticklabels(["Normal", "Attack"])
    a.set_xlabel("Prédit"); a.set_ylabel("Réel"); a.set_title(label, fontweight="bold")
fig.suptitle("Matrices de confusion — classification binaire (Attack / Normal)", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "cm_binary_all.png", dpi=170); plt.close()
bd = pd.DataFrame(brow); bd.round(4).to_csv(OUT / "binary_metrics.csv", index=False)

# --------------------------------------------------------- synthèse texte
L = []
for label in order:
    d = pc[pc.Model == label].sort_values("F1")
    good = d[d.F1 >= .98].Class.tolist(); weak = d[d.F1 < .90]
    L.append(f"== {label} ==\n  Très bien détectées (F1>=98%) : {', '.join(good) or '-'}\n  "
             + "Faibles (F1<90%) : " + (", ".join(f"{r.Class} (P={r.Precision:.0%}, R={r.Recall:.0%}, n={int(r.Support)})"
                                              for r in weak.itertuples()) or "-"))
    t = pd.DataFrame(conf_rows); t = t[t.Model == label].head(3)
    L.append("  Principales confusions : " + "; ".join(f"{r._2} -> {r._3} ({r.Count})" for r in t.itertuples()) + "\n")
(OUT / "summary.txt").write_text("\n".join(L), encoding="utf-8"); print("\n".join(L)); print(bd.round(4).to_string(index=False))
