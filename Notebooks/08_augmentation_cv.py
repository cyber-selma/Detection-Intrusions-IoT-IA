"""08 - Data augmentation (SMOTENC) pour les classes rares + validation croisée stratifiée.
Usage :
  python Notebooks\\08_augmentation_cv.py holdout          -> baseline vs SMOTENC sur le split 80/20 (DT, RF)
  python Notebooks\\08_augmentation_cv.py cv dt|rf         -> validation croisée 5 plis (baseline vs SMOTENC)
  python Notebooks\\08_augmentation_cv.py report           -> tableaux et figures de synthèse
La génération synthétique n'est appliquée QU'AU JEU D'APPRENTISSAGE (jamais au test / au pli de validation)."""
import sys, json, time
from collections import Counter
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, f1_score
from imblearn.over_sampling import SMOTENC
from imblearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent.parent
SPLIT = ROOT / "Dataset" / "Split"; OUT = ROOT / "Results" / "augmentation"; OUT.mkdir(parents=True, exist_ok=True)
lab = pd.read_csv(ROOT / "Results" / "tables" / "label_mapping.csv", index_col=0)["code"]; NAMES = {v: k for k, v in lab.items()}
CLASSES = sorted(NAMES); RARE = [k for k in CLASSES if NAMES[k] in ("DDOS_Slowloris", "Metasploit_Brute_Force_SSH", "NMAP_FIN_SCAN", "Wipro_bulb")]
TARGET = 300   # chaque classe < 300 exemples est complétée jusqu'à 300 (génération synthétique)
DROP = ["Attack_type", "Label_Binary"]

def strat(y):  return {c: TARGET for c, n in Counter(y).items() if n < TARGET}
def model(n):  return (DecisionTreeClassifier(class_weight="balanced", random_state=42) if n == "dt"
                       else RandomForestClassifier(n_estimators=100, class_weight="balanced", n_jobs=-1, random_state=42))
def per_class(y, p):
    pr, rc, f1, sp = precision_recall_fscore_support(y, p, labels=CLASSES, zero_division=0)
    return {NAMES[c]: dict(precision=float(a), recall=float(b), f1=float(d), support=int(s)) for c, a, b, d, s in zip(CLASSES, pr, rc, f1, sp)}
def summary(y, p):
    return dict(accuracy=accuracy_score(y, p), f1_macro=f1_score(y, p, average="macro", zero_division=0),
                f1_weighted=f1_score(y, p, average="weighted", zero_division=0))

mode = sys.argv[1]
# ------------------------------------------------------------------ hold-out
if mode == "holdout":
    tr, te = pd.read_csv(SPLIT / "train_scaled.csv"), pd.read_csv(SPLIT / "test_scaled.csv")
    X, y, Xt, yt = tr.drop(columns=DROP), tr["Attack_type"], te.drop(columns=DROP), te["Attack_type"]
    cat = [i for i, c in enumerate(X.columns) if set(X[c].unique()) <= {0, 1}]
    res = {}
    for m in ("dt", "rf"):
        for variant in ("baseline", "smotenc"):
            Xa, ya = X, y
            if variant == "smotenc":
                Xa, ya = SMOTENC(categorical_features=cat, sampling_strategy=strat, k_neighbors=5, random_state=42).fit_resample(X, y)
            t0 = time.time(); clf = model(m).fit(Xa, ya); tf = time.time() - t0; p = clf.predict(Xt)
            res[f"{m}|{variant}"] = dict(train_size=len(Xa), train_time=round(tf, 2), **summary(yt, p), per_class=per_class(yt, p))
            print(m, variant, len(Xa), f"acc={res[f'{m}|{variant}']['accuracy']:.4f} F1m={res[f'{m}|{variant}']['f1_macro']:.4f}", flush=True)
    json.dump(res, open(OUT / "holdout.json", "w"))
# ------------------------------------------------------------------ CV
elif mode == "cv":
    m = sys.argv[2]
    df = pd.concat([pd.read_csv(SPLIT / "train.csv"), pd.read_csv(SPLIT / "test.csv")], ignore_index=True)   # 117 922 flux, non mis à l'échelle
    X, y = df.drop(columns=DROP), df["Attack_type"].values
    binc = [c for c in X.columns if set(X[c].unique()) <= {0, 1}]; cont = [c for c in X.columns if c not in binc]
    X = X[cont + binc]; cat = list(range(len(cont), len(cont) + len(binc)))
    out = {}
    for variant in ("baseline", "smotenc"):
        ct = ColumnTransformer([("s", StandardScaler(), cont)], remainder="passthrough")      # scaler ajusté sur chaque pli d'apprentissage
        steps = [("prep", ct)] + ([("smote", SMOTENC(categorical_features=cat, sampling_strategy=strat, k_neighbors=5, random_state=42))] if variant == "smotenc" else []) + [("clf", model(m))]
        accs, f1s, yt_all, yp_all = [], [], [], []
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y)):
            pipe = Pipeline(steps).fit(X.iloc[a], y[a]); p = pipe.predict(X.iloc[b])
            accs.append(accuracy_score(y[b], p)); f1s.append(f1_score(y[b], p, average="macro", zero_division=0)); yt_all += list(y[b]); yp_all += list(p)
            print(m, variant, "pli", k + 1, f"F1m={f1s[-1]:.4f}", flush=True)
        out[variant] = dict(acc=accs, f1_macro=f1s, per_class=per_class(np.array(yt_all), np.array(yp_all)))
    json.dump(out, open(OUT / f"cv_{m}.json", "w"))
# ------------------------------------------------------------------ rapport
elif mode == "report":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    H = json.load(open(OUT / "holdout.json")); CV = {m: json.load(open(OUT / f"cv_{m}.json")) for m in ("dt", "rf")}
    MN = {"dt": "Decision Tree", "rf": "Random Forest"}; VN = {"baseline": "Sans augmentation", "smotenc": "Avec SMOTENC"}
    rare = [NAMES[k] for k in RARE]
    rows = []
    for m in ("dt", "rf"):
        for v in ("baseline", "smotenc"):
            h, c = H[f"{m}|{v}"], CV[m][v]
            rows.append({"Modèle": MN[m], "Variante": VN[v], "Taille train (hold-out)": h["train_size"],
                         "Hold-out Accuracy": h["accuracy"], "Hold-out F1-macro": h["f1_macro"],
                         "CV Accuracy (moy)": np.mean(c["acc"]), "CV Accuracy (écart-type)": np.std(c["acc"]),
                         "CV F1-macro (moy)": np.mean(c["f1_macro"]), "CV F1-macro (écart-type)": np.std(c["f1_macro"])})
    pd.DataFrame(rows).round(4).to_csv(OUT / "augmentation_summary.csv", index=False)
    pr = []
    for m in ("dt", "rf"):
        for v in ("baseline", "smotenc"):
            for cls in rare:
                d = CV[m][v]["per_class"][cls]; h = H[f"{m}|{v}"]["per_class"][cls]
                pr.append({"Modèle": MN[m], "Variante": VN[v], "Classe": cls, "Support (CV, 5 plis)": d["support"],
                           "CV Precision": d["precision"], "CV Recall": d["recall"], "CV F1": d["f1"],
                           "Hold-out Support": h["support"], "Hold-out Precision": h["precision"], "Hold-out Recall": h["recall"], "Hold-out F1": h["f1"]})
    prd = pd.DataFrame(pr); prd.round(4).to_csv(OUT / "rare_classes_detail.csv", index=False)
    print(pd.DataFrame(rows).round(4).to_string(index=False)); print(prd[["Modèle", "Variante", "Classe", "CV Precision", "CV Recall", "CV F1", "Hold-out F1"]].round(3).to_string(index=False))
    # figure
    col = {"baseline": "#1f4e79", "smotenc": "#e08a1e"}
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.2), gridspec_kw={"width_ratios": [1, 1.5]})
    a = ax[0]; pos = {("dt", "baseline"): 0.8, ("dt", "smotenc"): 1.2, ("rf", "baseline"): 2.3, ("rf", "smotenc"): 2.7}
    for (m, v), x in pos.items():
        vals = np.array(CV[m][v]["f1_macro"]) * 100
        a.bar(x, vals.mean(), .34, yerr=vals.std(), color=col[v], capsize=4, label=VN[v] if m == "dt" else None, alpha=.9)
        a.scatter([x] * len(vals), vals, color="k", s=14, zorder=3); a.text(x, vals.mean() + vals.std() + .35, f"{vals.mean():.1f}", ha="center", fontsize=9, fontweight="bold")
    a.set_xticks([1, 2.5]); a.set_xticklabels(["Decision Tree", "Random Forest"]); a.set_ylim(90, 101); a.set_ylabel("F1-macro (%)")
    a.set_title("Validation croisée 5 plis (points = plis)", fontweight="bold"); a.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2); a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=.25)
    a = ax[1]; x = np.arange(len(rare)); w = .2; k = 0
    for m in ("dt", "rf"):
        for v in ("baseline", "smotenc"):
            vals = [CV[m][v]["per_class"][c]["f1"] * 100 for c in rare]
            b = a.bar(x + (k - 1.5) * w, vals, w, color=col[v], alpha=1 if m == "rf" else .55, hatch="" if m == "rf" else "//", edgecolor="white", label=f"{MN[m]} — {VN[v]}")
            for r_, val in zip(b, vals): a.text(r_.get_x() + r_.get_width() / 2, val + 1, f"{val:.0f}", ha="center", fontsize=7.5)
            k += 1
    a.set_xticks(x); a.set_xticklabels([c.replace("Metasploit_Brute_Force_SSH", "Metasploit\nBrute_Force_SSH").replace("_", "\n", 1) if len(c) > 14 else c for c in rare]); a.set_ylim(0, 112)
    a.set_ylabel("F1 (%) — prédictions de tous les plis"); a.set_title("Classes rares : F1 avec / sans augmentation", fontweight="bold"); a.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2)
    a.spines[["top", "right"]].set_visible(False); a.grid(axis="y", alpha=.25)
    fig.suptitle("Effet de l'augmentation SMOTENC (appliquée au train uniquement)", fontsize=13, fontweight="bold"); plt.tight_layout(); plt.savefig(OUT / "augmentation_effect.png", dpi=170, bbox_inches="tight")
