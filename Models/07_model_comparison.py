"""07 - Comparaison des modèles (section 2.5 du rapport).
Compare Accuracy, Precision, Recall, F1, temps d'entraînement ; désigne le meilleur modèle
en binaire et en multi-classe. Lit Results/tables/res_*.json (produits par 05_model_training.py)."""
import json
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
TAB = ROOT / "Results" / "tables"; OUT = ROOT / "Results" / "comparison"; OUT.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame([json.loads(p.read_text()) for p in TAB.glob("res_*.json")])
ORDER = ["Decision Tree", "Random Forest", "Linear SVM (SGD, hinge)", "SVM (RBF, 15k subsample)"]
SHORT = {ORDER[0]: "Decision Tree", ORDER[1]: "Random Forest", ORDER[2]: "Linear SVM", ORDER[3]: "SVM RBF"}
COL = {"Decision Tree": "#2e8b57", "Random Forest": "#1f4e79", "Linear SVM": "#b03a48", "SVM RBF": "#e08a1e"}
df["Model"] = df["Model"].map(SHORT)
M = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]
TASKS = {"binary": "Binaire (Attack / Normal)", "multi": "Multi-classe (12 types d'attaque)"}

# ---------------------------------------------------------------- tables + meilleur modèle
best = []
for t in TASKS:
    d = df[df.Task == t].set_index("Model").loc[list(SHORT.values())]
    # critère : F1-macro (robuste au déséquilibre) -> puis Recall-macro -> puis temps d'entraînement
    d["Rang"] = d.sort_values(["F1 (macro)", "Recall (macro)", "Train time (s)"], ascending=[False, False, True]).reset_index().reset_index().set_index("Model")["index"] + 1
    d = d.sort_values("Rang")
    d[["Rang"] + M + ["F1 (weighted)", "Train time (s)", "Predict time (s)", "Train size"]].round(4).to_csv(OUT / f"comparison_{t}.csv")
    best.append({"Task": t, "Best model": d.index[0], "F1 (macro)": d.iloc[0]["F1 (macro)"],
                 "2nd": d.index[1], "F1 2nd": d.iloc[1]["F1 (macro)"],
                 "Gap F1 (pts)": round(100 * (d.iloc[0]["F1 (macro)"] - d.iloc[1]["F1 (macro)"]), 2)})
    print(f"\n=== {TASKS[t]} ===\n", d[["Rang"] + M + ["Train time (s)"]].round(4).to_string())
pd.DataFrame(best).round(4).to_csv(OUT / "best_models.csv", index=False); print("\n", pd.DataFrame(best).round(4).to_string(index=False))

# ---------------------------------------------------------------- figure 1 : métriques
fig, ax = plt.subplots(1, 2, figsize=(14, 5.4), sharey=True)
for a, t in zip(ax, TASKS):
    d = df[df.Task == t].set_index("Model").loc[list(SHORT.values())]; x = np.arange(len(M)); w = .2
    for i, m in enumerate(d.index):
        v = d.loc[m, M].values.astype(float); b = a.bar(x + (i - 1.5) * w, v, w, label=m, color=COL[m])
        for r, val in zip(b, v): a.text(r.get_x() + r.get_width() / 2, val + .004, f"{val*100:.1f}", ha="center", fontsize=7.5)
    a.set_xticks(x); a.set_xticklabels(["Accuracy", "Precision\n(macro)", "Recall\n(macro)", "F1\n(macro)"])
    a.set_ylim(.6, 1.05); a.set_title(TASKS[t], fontweight="bold"); a.grid(axis="y", alpha=.25); a.spines[["top", "right"]].set_visible(False)
ax[0].set_ylabel("Score"); ax[0].legend(frameon=False, loc="lower left", fontsize=9)
fig.suptitle("RT-IoT2022 — Comparaison des 4 modèles (jeu de test)", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "comparison_metrics.png", dpi=170); plt.close()

# ---------------------------------------------------------------- figure 2 : temps vs F1
fig, ax = plt.subplots(1, 2, figsize=(13, 5))
for a, t in zip(ax, TASKS):
    d = df[df.Task == t].set_index("Model")
    for m in SHORT.values():
        a.scatter(d.loc[m, "Train time (s)"], d.loc[m, "F1 (macro)"] * 100, s=260, color=COL[m], edgecolor="k", zorder=3)
        a.annotate(m, (d.loc[m, "Train time (s)"], d.loc[m, "F1 (macro)"] * 100), xytext=(9, 7), textcoords="offset points", fontsize=9, fontweight="bold")
    a.set_xscale("log"); a.set_xlim(.25, 25); a.set_xlabel("Temps d'entraînement (s, échelle log)"); a.set_ylabel("F1-macro (%)")
    a.set_title(TASKS[t], fontweight="bold"); a.grid(alpha=.25); a.spines[["top", "right"]].set_visible(False)
fig.suptitle("Compromis performance / temps d'entraînement (en haut à gauche = idéal)", fontsize=13, fontweight="bold")
plt.tight_layout(); plt.savefig(OUT / "time_vs_f1.png", dpi=170); plt.close()

# ---------------------------------------------------------------- figure 3 : tableau final
rows, cells = [], []
for t in TASKS:
    d = df[df.Task == t].set_index("Model").loc[list(SHORT.values())].sort_values("F1 (macro)", ascending=False)
    for m, r in d.iterrows():
        rows.append((TASKS[t].split(" (")[0], m)); cells.append([f"{r[c]*100:.2f}" for c in M] + [f"{r['Train time (s)']:.2f}", f"{r['Predict time (s)']:.2f}"])
fig, ax = plt.subplots(figsize=(12.5, 4.6)); ax.axis("off")
tb = ax.table(cellText=[[a, b] + c for (a, b), c in zip(rows, cells)],
              colLabels=["Tâche", "Modèle", "Accuracy %", "Precision %", "Recall %", "F1 %", "Train (s)", "Predict (s)"], loc="center", cellLoc="center")
tb.auto_set_font_size(False); tb.set_fontsize(10); tb.scale(1, 1.7)
for j in range(8): tb[0, j].set_facecolor("#1f4e79"); tb[0, j].set_text_props(color="white", fontweight="bold")
for i in (1, 5):
    for j in range(8): tb[i, j].set_facecolor("#d9efdc"); tb[i, j].set_text_props(fontweight="bold")
ax.set_title("Tableau comparatif final (macro-moyennes ; en vert : meilleur modèle par tâche)", fontweight="bold", pad=10)
plt.tight_layout(); plt.savefig(OUT / "final_comparison_table.png", dpi=170); plt.close()
