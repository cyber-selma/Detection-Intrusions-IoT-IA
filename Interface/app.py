"""NIDS IoT - RT-IoT2022 | Interface Streamlit (2 pages : Dashboard, Results).
Lit UNIQUEMENT les fichiers existants du projet (Results/, Models/, Dataset/Split/). Aucune valeur inventee.
Lancer :  streamlit run Interface/app.py   (depuis la racine du projet)"""
import json
from pathlib import Path
import joblib, numpy as np, pandas as pd, plotly.express as px, streamlit as st

ROOT = Path(__file__).resolve().parents[1]
TAB, COMP, MOD, SPLIT = ROOT/"Results"/"tables", ROOT/"Results"/"comparison", ROOT/"Models", ROOT/"Dataset"/"Split"
LABELS = ["Attack_type", "Label_Binary"]
BIN = {0: "Normal", 1: "Attack"}
st.set_page_config(page_title="NIDS IoT · RT-IoT2022", page_icon="🛡️", layout="wide")

# ---------- Style cybersecurite (theme sombre, accents bleu/cyan) ----------
st.markdown("""<style>
.stApp{background:#ffffff}
[data-testid=stSidebar]{background:#d9e2f3;border-right:1px solid #1f4e79}
h1,h2,h3{color:#1f4e79;letter-spacing:.2px}
.card{background:#ffffff;border:1px solid #c5d3ea;border-top:4px solid #1f4e79;border-radius:12px;padding:14px 16px;height:100%;box-shadow:0 1px 4px rgba(31,78,121,.10)}
.card .v{font-size:1.8rem;font-weight:700;color:#1f4e79;line-height:1.2}.card .l{color:#4a5568;font-size:.85rem}.card .s{color:#718096;font-size:.75rem;margin-top:2px}
.pill{display:inline-block;padding:2px 10px;border-radius:99px;background:#d9e2f3;color:#1f4e79;font-size:.75rem;margin-right:6px;font-weight:600}
.res{border-radius:12px;padding:16px 20px;font-size:1.3rem;font-weight:700;color:#1a202c}.ok{background:#d9efdc;border:2px solid #2e8b57}.bad{background:#f7dde0;border:2px solid #b03a48}
</style>""", unsafe_allow_html=True)

# ---------- Chargement (donnees existantes) ----------
def need(*paths):
    miss = [str(p.relative_to(ROOT)) for p in paths if not p.exists()]
    if miss: st.error("Fichiers manquants dans le projet : " + ", ".join(miss)); st.stop()

@st.cache_data
def csv(p): return pd.read_csv(p)

@st.cache_data
def registry():  # une ligne par (modele, tache), lue depuis les res_*.json ecrits par 05_model_training.py
    rows = []
    for p in sorted(TAB.glob("res_*_*.json")):
        r = json.loads(p.read_text()); r["key"] = p.stem[4:].rsplit("_", 1)[0]; rows.append(r)
    return pd.DataFrame(rows)

@st.cache_data
def multi_names(): m = csv(TAB/"label_mapping.csv"); return dict(zip(m["code"], m.iloc[:, 0]))

@st.cache_resource
def load_model(key, task): return joblib.load(MOD/f"{key}_{task}.joblib")

@st.cache_resource
def load_test(): return joblib.load(MOD/"scaler.joblib"), pd.read_csv(SPLIT/"test.csv")

def card(label, value, sub=""):
    return f'<div class="card"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'

def cards(items):
    for c, it in zip(st.columns(len(items)), items): c.markdown(card(*it), unsafe_allow_html=True)

PAL = [("Decision", "#2e8b57"), ("Forest", "#1f4e79"), ("Linear", "#b03a48"), ("RBF", "#e08a1e")]  # couleurs exactes des figures du projet
def mcol(name): return next((c for k, c in PAL if k in name), "#1f4e79")

def img(rel, cap=None):  # affiche une figure DEJA produite par le projet, sans la modifier
    p = ROOT/"Results"/rel
    if p.exists(): st.image(str(p), caption=cap, width="stretch")
    else: st.warning(f"Image manquante : Results/{rel}")

def dark(fig, h=380):
    fig.update_layout(template="plotly_white", height=h, paper_bgcolor="white", plot_bgcolor="white", margin=dict(t=50, b=20, l=10, r=10))
    return fig

need(TAB/"comparison_before_after.csv", TAB/"comparison_classes_multiclass.csv", TAB/"comparison_classes_binary.csv", TAB/"label_mapping.csv", COMP/"best_models.csv")
reg = registry()
need(*[TAB/f"cm_{k}_{t}.npy" for k, t in zip(reg.key, reg.Task)])

# ===================== PAGE 1 : DASHBOARD =====================
def dashboard():
    st.title("🛡️ Artificial Intelligence for Intrusion Detection in IoT Networks")
    st.markdown("Détection d’intrusions et classification des attaques dans les réseaux IoT par apprentissage automatique (Decision Tree, Random Forest, SVM).  \n"
                '<span class="pill">Dataset : RT-IoT2022</span><span class="pill">Master — Sécurité Informatique</span>', unsafe_allow_html=True)
    ba = csv(TAB/"comparison_before_after.csv").set_index("Characteristic"); n = lambda s: int(str(s).replace(",", ""))
    b = lambda k: ba.loc[k, "Before cleaning"]; a = lambda k: ba.loc[k, "After cleaning"]
    st.subheader("📊 Statistiques du dataset (fichier brut)")
    cards([("Échantillons", b("Records (rows)"), f"{a('Records (rows)')} après nettoyage"), ("Features d’origine", b("Columns"), f"{a('Columns')} après nettoyage"),
           ("Classes d’attaque", b("Classes (Attack_type)"), "Attack_type"), ("Valeurs manquantes", b("Missing values"), "aucune"),
           ("Doublons", b("Duplicates (raw file)"), f"{b('Duplicates (ignoring the index)')} réels cachés par l’index")])
    st.subheader("📈 Distribution des classes")
    mc, bc = csv(TAB/"comparison_classes_multiclass.csv"), csv(TAB/"comparison_classes_binary.csv")
    c1, c2 = st.columns([3, 2])
    c1.plotly_chart(dark(px.bar(mc.sort_values("Before"), x="Before", y="Attack_type", orientation="h", log_x=True, color="Before", color_continuous_scale="Blues", title="12 classes (échelle log, avant nettoyage)")), width="stretch")
    c2.plotly_chart(dark(px.pie(bc, names="Binary class", values="Before", hole=.55, color="Binary class", color_discrete_map={"Normal": "#2e8b57", "Attack": "#b03a48"}, title="Normal vs Attack (avant)")), width="stretch")
    with st.expander("Pourcentages par classe (avant / après nettoyage)"):
        st.dataframe(mc, hide_index=True, width="stretch")
    st.subheader("🧹 Prétraitement : avant / après")
    st.dataframe(ba.reset_index(), hide_index=True, width="stretch")
    st.markdown("**🖼️ Figures du prétraitement (générées par le projet)**")
    g1, g2 = st.columns(2)
    with g1: img("figures/classes_before_after.png"); img("figures/feature_scaling_before_after.png")
    with g2: img("figures/binary_before_after.png"); img("figures/table_before_after.png")
    ss = csv(TAB/"scaling_summary.csv") if (TAB/"scaling_summary.csv").exists() else None
    tr = reg.iloc[0]["Train size"]
    S = joblib.load(MOD/"scaler.joblib") if (MOD/"scaler.joblib").exists() else None
    st.markdown("**Étapes réalisées dans le pipeline :**")
    st.markdown(f"1. **Nettoyage** : suppression de la colonne d’index (risque de fuite), de la colonne constante, des {n(b('Duplicates (ignoring the index)')):,} doublons réels et des features corrélées (|corr| > 0.95).  \n"
                "2. **Étiquettes** : `Attack_type` (12 classes, multi-classe) et `Label_Binary` (Normal=0 / Attack=1).  \n"
                "3. **Encodage** : `proto` et `service` en one-hot.  \n"
                f"4. **Découpage** train/test stratifié : {tr:,} flux d’entraînement.  \n"
                + (f"5. **Standardisation** (StandardScaler, ajusté sur le train) de {len(S['continuous'])} features continues ; {len(S['binary'])} features binaires inchangées." if S else ""))
    if ss is not None: st.dataframe(ss, hide_index=True, width="stretch")
    st.subheader("🤖 Modèles utilisés")
    desc = {"dt": ("Decision Tree", "Arbre de décision interprétable, class_weight équilibré."), "rf": ("Random Forest", "Ensemble d’arbres de décision."),
            "linsvm": ("Linear SVM", "SVM linéaire (SGD, perte hinge) sur tout le train."), "rbfsvm": ("RBF SVM", "SVM à noyau RBF, sous-échantillon du train (coût élevé).")}
    cols = st.columns(4)
    for c, (k, (nm, d)) in zip(cols, desc.items()):
        r = reg[(reg.key == k) & (reg.Task == "binary")].iloc[0]
        c.markdown(card(nm, f"{int(r['Train size']):,}", f"flux d’entraînement · {d}"), unsafe_allow_html=True)
    st.subheader("🏆 Résumé des résultats finaux")
    bm = csv(COMP/"best_models.csv").set_index("Task")
    cards([("Meilleur modèle — Binaire", bm.loc["binary", "Best model"], f"F1 macro = {bm.loc['binary', 'F1 (macro)']:.4f}"),
           ("Meilleur modèle — Multi-classe", bm.loc["multi", "Best model"], f"F1 macro = {bm.loc['multi', 'F1 (macro)']:.4f}")])

# ===================== PAGE 2 : RESULTS =====================
MET = ["Accuracy", "Precision (macro)", "Recall (macro)", "F1 (macro)"]

def parse_report(path):  # transforme le classification_report (txt) en tableau
    rows = []
    for ln in path.read_text().splitlines():
        p = ln.split()
        if len(p) >= 5 and all(x.replace(".", "", 1).isdigit() for x in p[-4:]):
            nm = " ".join(p[:-4]); nm = multi_names().get(int(nm), nm) if nm.isdigit() else nm
            rows.append([nm] + [float(x) for x in p[-4:-1]] + [int(float(p[-1]))])
    return pd.DataFrame(rows, columns=["Classe", "Precision", "Recall", "F1-score", "Support"])

def task_tab(task):
    df = reg[reg.Task == task].sort_values("F1 (macro)", ascending=False).reset_index(drop=True)
    st.success(f"🏆 Meilleur modèle : **{df.loc[0, 'Model']}** — F1 macro {df.loc[0, 'F1 (macro)']:.4f} · Accuracy {df.loc[0, 'Accuracy']:.4f}")
    cols = ["Model"] + MET + ["Train time (s)", "Predict time (s)"]
    st.dataframe(df[cols].style.apply(lambda r: ["background-color:#d9efdc;color:#1a202c;font-weight:700" if r.name == 0 else ""] * len(r), axis=1)
                 .format({m: "{:.4f}" for m in MET}), hide_index=True, width="stretch")
    st.plotly_chart(dark(px.bar(df.melt("Model", MET), x="variable", y="value", color="Model", color_discrete_map={m: mcol(m) for m in df.Model}, barmode="group", title="Métriques par modèle (moyennes macro)").update_yaxes(range=[min(.7, df[MET].min().min() - .02), 1])), width="stretch")
    m = st.selectbox("Modèle à détailler", df.Model, key=f"m_{task}"); key = df[df.Model == m].key.iloc[0]
    labs = [BIN[i] for i in (0, 1)] if task == "binary" else [multi_names()[i] for i in sorted(multi_names())]
    cm = np.load(TAB/f"cm_{key}_{task}.npy"); norm = st.toggle("Normaliser par ligne (rappel)", value=task == "multi", key=f"n_{task}")
    z = cm / cm.sum(1, keepdims=True) if norm else cm
    fig = px.imshow(z, x=labs, y=labs, text_auto=".2f" if norm else True, color_continuous_scale="Blues", labels=dict(x="Prédit", y="Réel"), title=f"Matrice de confusion — {m}")
    st.plotly_chart(dark(fig, 560 if task == "multi" else 420), width="stretch")
    st.markdown("**Classification report**")
    rp = TAB/f"report_{key}_{task}.txt"
    if rp.exists():
        r = parse_report(rp)
        if task == "binary": r["Classe"] = r["Classe"].replace({"0": "Normal", "1": "Attack"})
        st.dataframe(r.style.format({c: "{:.4f}" for c in ["Precision", "Recall", "F1-score"]}), hide_index=True, width="stretch")
    st.markdown("**🖼️ Figures du projet**")
    if task == "binary": img("evaluation/cm_binary_all.png")
    else:
        img("evaluation/per_class_heatmaps.png")
        x1, x2 = st.columns(2)
        with x1: img("evaluation/cm_dt_multi.png"); img("evaluation/cm_linsvm_multi.png")
        with x2: img("evaluation/cm_rf_multi.png"); img("evaluation/cm_rbfsvm_multi.png")

def comparison_tab():
    st.markdown("**🖼️ Figures de comparaison (générées par le projet)**")
    img("comparison/comparison_metrics.png"); img("comparison/time_vs_f1.png"); img("comparison/final_comparison_table.png")
    st.markdown("**📊 Graphiques interactifs**")
    d = reg.assign(Task=reg.Task.map({"binary": "Binaire", "multi": "Multi-classe"}))
    for col, t in [("F1 (macro)", "F1-score (macro)"), ("Accuracy", "Accuracy")]:
        st.plotly_chart(dark(px.bar(d, x="Model", y=col, color="Task", barmode="group", title=f"{t} : binaire vs multi-classe", color_discrete_map={"Binaire": "#1f4e79", "Multi-classe": "#e08a1e"}).update_yaxes(range=[.7, 1])), width="stretch")
    c1, c2 = st.columns(2)
    for c, col in [(c1, "Train time (s)"), (c2, "Predict time (s)")]:
        c.plotly_chart(dark(px.bar(d, x="Model", y=col, color="Task", barmode="group", log_y=True, title=f"{col} (échelle log)", color_discrete_map={"Binaire": "#1f4e79", "Multi-classe": "#e08a1e"})), width="stretch")
    st.markdown("**🏅 Classement final (selon le F1 macro)**")
    rk = reg.copy(); rk["Rang"] = rk.groupby("Task")["F1 (macro)"].rank(ascending=False).astype(int)
    p = rk.pivot(index="Model", columns="Task", values=["F1 (macro)", "Rang"]); p.columns = [f"{a} {'binaire' if b == 'binary' else 'multi'}" for a, b in p.columns]
    p["Rang moyen"] = p[["Rang binaire", "Rang multi"]].mean(axis=1); st.dataframe(p.sort_values("Rang moyen").style.format({"F1 (macro) binary": "{:.4f}", "F1 (macro) binaire": "{:.4f}", "F1 (macro) multi": "{:.4f}"}), width="stretch")

    ag = COMP.parent/"augmentation"/"augmentation_summary.csv"  # resultats SMOTENC deja produits par le projet
    if ag.exists():
        st.markdown("**🧪 Augmentation SMOTENC + validation croisée (5 plis)**")
        st.dataframe(pd.read_csv(ag), hide_index=True, width="stretch")
        st.caption("SMOTENC n’est appliqué qu’au jeu d’apprentissage. Il n’améliore pas le F1 macro : les classes rares sont déjà gérées par class_weight.")
        img("augmentation/augmentation_effect.png")

def predict_section():
    st.divider(); st.subheader("🔍 Test a Prediction")
    need(SPLIT/"test.csv", MOD/"scaler.joblib"); S, te = load_test(); feats = [c for c in te.columns if c not in LABELS]
    c1, c2, c3 = st.columns(3)
    task = c1.radio("Classification", ["Binaire", "Multi-classe"], horizontal=True); tk = "binary" if task == "Binaire" else "multi"
    models = reg[reg.Task == tk]; mname = c2.selectbox("Modèle entraîné", models.Model)
    names = multi_names(); cls = c3.selectbox("Filtrer par vraie classe", ["(toutes)"] + [names[i] for i in sorted(names)])
    idx = te.index[te.Attack_type == {v: k for k, v in names.items()}[cls]] if cls != "(toutes)" else te.index
    pos = st.slider("Échantillon du jeu de test", 0, len(idx) - 1, 0) if len(idx) > 1 else 0
    i = idx[pos]
    if st.button("▶ Lancer la prédiction", type="primary"):
        key = models[models.Model == mname].key.iloc[0]; model = load_model(key, tk)
        X = te.loc[[i], feats].astype("float64"); X[S["continuous"]] = S["scaler"].transform(X[S["continuous"]])  # meme pipeline que l'entrainement
        pred = int(model.predict(X)[0]); true = int(te.loc[i, "Label_Binary" if tk == "binary" else "Attack_type"])
        nm = BIN if tk == "binary" else names
        attack = pred == 1 if tk == "binary" else names[pred] not in ("Thing_Speak", "MQTT_Publish", "Wipro_bulb")
        st.markdown(f'<div class="res {"bad" if attack else "ok"}">{"🚨 Attack" if attack else "✅ Normal"} — classe prédite : {nm[pred]}</div>', unsafe_allow_html=True)
        k1, k2 = st.columns(2)
        k1.markdown(card("Classe réelle", nm[true], "✔ prédiction correcte" if pred == true else "✘ prédiction incorrecte"), unsafe_allow_html=True)
        if hasattr(model, "predict_proba"):
            pr = model.predict_proba(X)[0]; k2.markdown(card("Confiance", f"{pr.max():.1%}", "predict_proba du modèle"), unsafe_allow_html=True)
        else: k2.markdown(card("Confiance", "N/A", "non supportée par ce modèle (SVM sans probabilités)"), unsafe_allow_html=True)

def results():
    st.title("📑 Results")
    t1, t2, t3 = st.tabs(["Binary Classification", "Multi-class Classification", "Model Comparison"])
    with t1: task_tab("binary")
    with t2: task_tab("multi")
    with t3: comparison_tab()
    predict_section()

# ---------- Navigation (2 pages) ----------
st.sidebar.markdown("## 🛡️ NIDS IoT")
page = st.sidebar.radio("Navigation", ["Dashboard", "Results"], label_visibility="collapsed")
st.sidebar.caption("RT-IoT2022 · Decision Tree · Random Forest · Linear SVM · RBF SVM")
dashboard() if page == "Dashboard" else results()
