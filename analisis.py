"""
TFM - Clasificación del riesgo de enfermedad coronaria con aprendizaje automático
Análisis reproducible: regresión logística vs. random forest, con dos conjuntos
de variables (factores de riesgo clásicos vs. conjunto completo).

Datos: UCI Heart Disease, subconjunto Cleveland (303 pacientes).
  Janosi, Steinbrunn, Pfisterer & Detrano (1989). UCI ML Repository.
  https://doi.org/10.24432/C52P4X  (licencia CC BY 4.0)
  Fichero usado: heart.csv, facilitado por el máster (303 pacientes de Cleveland).
  Coincide celda a celda con processed.cleveland.data del repositorio UCI salvo en
  6 valores que en UCI faltan ("?") y en heart.csv vienen ya rellenos (ca = 0, thal = 3).
  Desenlace: atributo "num" dicotomizado (0 = sin enfermedad; 1-4 = enfermedad).

Ejecución:  python3 analisis.py   (genera ./resultados y ./figuras)
Semilla fija (2025) -> resultados idénticos en cada ejecución.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, accuracy_score, brier_score_loss,
                             confusion_matrix, roc_curve)
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
SEED = 2025
N_SPLITS, N_REPEATS = 5, int(os.environ.get("N_REPEATS", 20))  # 20 en el análisis final
BASE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(BASE, "resultados")
FIG = os.path.join(BASE, "figuras")
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

BLUE, ORANGE, INK, INK2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": INK2,
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.dpi": 200, "savefig.bbox": "tight",
})

# ---------------------------------------------------------------- 1. Datos
COLS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach", "exang", "oldpeak", "slope", "ca",
        "thal", "num"]
raw = pd.read_csv(os.path.join(BASE, "datos", "heart.csv"))
assert list(raw.columns) == COLS and len(raw) == 303 and not raw.isna().any().any()
# Fichero original UCI, solo para localizar los 6 valores que heart.csv trae ya rellenos
uci = pd.read_csv(os.path.join(BASE, "datos", "processed.cleveland.data"), header=None, names=COLS, na_values="?")
rellenados = uci[["ca", "thal"]].isna().any(axis=1).values
df = pd.DataFrame({
    "edad": raw["age"],
    "sexo_varon": raw["sex"].astype(int),
    "tipo_dolor": raw["cp"].map({1: "típica", 2: "atípica", 3: "no anginoso", 4: "asintomático"}),
    "pas_reposo": raw["trestbps"],
    "colesterol": raw["chol"],
    "glucemia_120": raw["fbs"].astype(int),
    "ecg_reposo": raw["restecg"].map({0: "normal", 1: "alteración ST-T", 2: "HVI"}),
    "fc_max": raw["thalach"],
    "angina_esfuerzo": raw["exang"].astype(int),
    "depresion_st": raw["oldpeak"],
    "pendiente_st": raw["slope"].map({1: "ascendente", 2: "plana", 3: "descendente"}),
    "n_vasos": raw["ca"],
    "talio": raw["thal"].map({3: "normal", 6: "defecto fijo", 7: "defecto reversible"}),
})
y = (raw["num"] > 0).astype(int).values  # 0 = sin enfermedad; 1-4 = estenosis >50 % en >=1 vaso

NUM_ALL = ["edad", "pas_reposo", "colesterol", "fc_max", "depresion_st", "n_vasos"]
BIN_ALL = ["sexo_varon", "glucemia_120", "angina_esfuerzo"]
CAT_ALL = ["tipo_dolor", "ecg_reposo", "pendiente_st", "talio"]
SETS = {
    "Clásico (5 var.)": dict(num=["edad", "pas_reposo", "colesterol"], bin=["sexo_varon", "glucemia_120"], cat=[]),
    "Completo (13 var.)": dict(num=NUM_ALL, bin=BIN_ALL, cat=CAT_ALL),
}

# ---------------------------------------------------------------- 2. Descriptivo (Tabla 1)
rows = []
for v in ["edad", "pas_reposo", "colesterol", "fc_max", "depresion_st"]:
    a, b = df.loc[y == 0, v], df.loc[y == 1, v]
    p = stats.ttest_ind(a, b, equal_var=False).pvalue
    rows.append([v, f"{df[v].mean():.1f} ({df[v].std():.1f})", f"{a.mean():.1f} ({a.std():.1f})",
                 f"{b.mean():.1f} ({b.std():.1f})", p, "media (DE); t de Welch"])
for v in ["sexo_varon", "glucemia_120", "angina_esfuerzo"]:
    tab = pd.crosstab(df[v], y)
    p = stats.chi2_contingency(tab)[1]
    f = lambda s: f"{int(s.sum())} ({100*s.mean():.1f} %)"
    rows.append([v, f(df[v]), f(df.loc[y == 0, v]), f(df.loc[y == 1, v]), p, "n (%); ji cuadrado"])
for v in CAT_ALL + ["n_vasos"]:
    tab = pd.crosstab(df[v], y)
    p = stats.chi2_contingency(tab)[1]
    for lvl in tab.index:
        n_t = int((df[v] == lvl).sum())
        rows.append([f"{v} = {lvl}", f"{n_t} ({100*n_t/len(df):.1f} %)",
                     f"{tab.loc[lvl, 0]} ({100*tab.loc[lvl, 0]/(y == 0).sum():.1f} %)",
                     f"{tab.loc[lvl, 1]} ({100*tab.loc[lvl, 1]/(y == 1).sum():.1f} %)", p, "n (%); ji cuadrado"])
t1 = pd.DataFrame(rows, columns=["variable", "total", "sin_enfermedad", "con_enfermedad", "p", "estadistico"])
t1.to_csv(os.path.join(OUT, "tabla1_descriptiva.csv"), index=False)
missing = {"n_vasos": int(df["n_vasos"].isna().sum()), "talio": int(df["talio"].isna().sum()),
           "rellenados_en_heart_csv": {"n_vasos": int(uci["ca"].isna().sum()), "talio": int(uci["thal"].isna().sum()),
                                       "pacientes": int(rellenados.sum())}}


# ---------------------------------------------------------------- 3. Modelos
# Categorías de referencia (las más "normales" o frecuentes) para interpretar las odds ratios
REF = {"tipo_dolor": "asintomático", "ecg_reposo": "normal", "pendiente_st": "ascendente", "talio": "normal"}


def preprocessor(s, scale=True):
    num_steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    tr = [("num", Pipeline(num_steps), s["num"]), ("bin", "passthrough", s["bin"])]
    if s["cat"]:
        tr.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                    ("oh", OneHotEncoder(handle_unknown="ignore", drop=[REF[c] for c in s["cat"]]))]), s["cat"]))
    return ColumnTransformer(tr)


def make_model(name, s):
    if name == "Regresión logística":
        return Pipeline([("pre", preprocessor(s)), ("clf", LogisticRegression(C=1.0, max_iter=5000))])
    return Pipeline([("pre", preprocessor(s, scale=False)),
                     ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                                                    random_state=SEED, n_jobs=-1))])


MODELS = ["Regresión logística", "Random forest"]
cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
splits = list(cv.split(df, y))


def calib(y_true, p):
    """Intercepto (calibración global, con offset) y pendiente de calibración."""
    lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
    slope = sm.GLM(y_true, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    inter = sm.GLM(y_true, np.ones_like(lp), family=sm.families.Binomial(), offset=lp).fit().params[0]
    return inter, slope


fold_metrics, oof = [], {}
for sname, s in SETS.items():
    cols = s["num"] + s["bin"] + s["cat"]
    for m in MODELS:
        key = f"{m} | {sname}"
        P = np.zeros((N_REPEATS, len(y)))
        for i, (tr, te) in enumerate(splits):
            mdl = make_model(m, s).fit(df.iloc[tr][cols], y[tr])
            p = mdl.predict_proba(df.iloc[te][cols])[:, 1]
            P[i // N_SPLITS, te] = p
            yhat = (p >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y[te], yhat, labels=[0, 1]).ravel()
            fold_metrics.append(dict(modelo=m, variables=sname, rep=i // N_SPLITS, fold=i,
                                     auc=roc_auc_score(y[te], p), exactitud=accuracy_score(y[te], yhat),
                                     sensibilidad=tp / (tp + fn), especificidad=tn / (tn + fp),
                                     brier=brier_score_loss(y[te], p)))
        oof[key] = P
fm = pd.DataFrame(fold_metrics)
fm.to_csv(os.path.join(OUT, "metricas_por_particion.csv"), index=False)

# Resumen: media (DE) sobre 100 particiones + IC95 % percentil del AUC agregado por repetición
summary = []
for (m, sname), g in fm.groupby(["modelo", "variables"], sort=False):
    P = oof[f"{m} | {sname}"]
    rep_auc = [roc_auc_score(y, P[r]) for r in range(N_REPEATS)]
    cal = np.array([calib(y, P[r]) for r in range(N_REPEATS)])
    row = dict(modelo=m, variables=sname)
    for k in ["auc", "exactitud", "sensibilidad", "especificidad", "brier"]:
        row[k + "_media"], row[k + "_de"] = g[k].mean(), g[k].std()
    row["auc_agregado_media"] = float(np.mean(rep_auc))
    row["auc_agregado_min"], row["auc_agregado_max"] = float(np.min(rep_auc)), float(np.max(rep_auc))
    row["cal_intercepto"], row["cal_pendiente"] = float(cal[:, 0].mean()), float(cal[:, 1].mean())
    summary.append(row)
summ = pd.DataFrame(summary)
summ.to_csv(os.path.join(OUT, "resumen_modelos.csv"), index=False)


# Comparaciones: t de Student corregida para remuestreo (Nadeau y Bengio, 2003)
def corrected_t(a, b):
    d = np.asarray(a) - np.asarray(b)
    n = len(d)
    ratio = 1 / (N_SPLITS - 1)  # n_test / n_train en 5-fold
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / n + ratio) * var)
    p = 2 * stats.t.sf(abs(t), n - 1)
    half = stats.t.ppf(0.975, n - 1) * np.sqrt((1 / n + ratio) * var)
    return dict(dif_media=float(d.mean()), ic95_inf=float(d.mean() - half), ic95_sup=float(d.mean() + half),
                t=float(t), p=float(p))


def auc_of(m, s):
    return fm[(fm.modelo == m) & (fm.variables == s)].sort_values("fold")["auc"].values


C, K = "Completo (13 var.)", "Clásico (5 var.)"
comps = {
    "RF - RL (completo)": corrected_t(auc_of("Random forest", C), auc_of("Regresión logística", C)),
    "RF - RL (clásico)": corrected_t(auc_of("Random forest", K), auc_of("Regresión logística", K)),
    "Completo - clásico (RL)": corrected_t(auc_of("Regresión logística", C), auc_of("Regresión logística", K)),
    "Completo - clásico (RF)": corrected_t(auc_of("Random forest", C), auc_of("Random forest", K)),
}
json.dump(comps, open(os.path.join(OUT, "comparaciones.json"), "w"), indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- 4. Interpretabilidad
# 4a. Odds ratios: regresión logística sin penalizar sobre todos los datos (statsmodels)
sC = SETS[C]
pre = preprocessor(sC).fit(df[sC["num"] + sC["bin"] + sC["cat"]])
X = pre.transform(df[sC["num"] + sC["bin"] + sC["cat"]])
names = (sC["num"] + sC["bin"] + list(pre.named_transformers_["cat"].named_steps["oh"].get_feature_names_out(sC["cat"])))
logit = sm.Logit(y, sm.add_constant(np.asarray(X, dtype=float))).fit(disp=0)
ci = logit.conf_int()
orr = pd.DataFrame({"variable": names, "OR": np.exp(logit.params[1:]), "IC95_inf": np.exp(ci[1:, 0]),
                    "IC95_sup": np.exp(ci[1:, 1]), "p": logit.pvalues[1:]})
orr.to_csv(os.path.join(OUT, "odds_ratios_completo.csv"), index=False)

# 4b. Importancia por permutación del RF (en las particiones de test de la 1.ª repetición)
imp = []
for i, (tr, te) in enumerate(splits[:N_SPLITS]):
    cols = sC["num"] + sC["bin"] + sC["cat"]
    mdl = make_model("Random forest", sC).fit(df.iloc[tr][cols], y[tr])
    r = permutation_importance(mdl, df.iloc[te][cols], y[te], scoring="roc_auc", n_repeats=20, random_state=SEED)
    imp.append(r.importances_mean)
impdf = pd.DataFrame({"variable": cols, "importancia": np.mean(imp, axis=0),
                      "de": np.std(imp, axis=0)}).sort_values("importancia", ascending=False)
impdf.to_csv(os.path.join(OUT, "importancia_rf.csv"), index=False)

# ---------------------------------------------------------------- 5. Análisis de sensibilidad
sens = {}
# 5a. Excluyendo los 6 pacientes con valores rellenados en heart.csv (casos completos en UCI)
cc = ~rellenados
cvc = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS, random_state=SEED)
for m in MODELS:
    cols = sC["num"] + sC["bin"] + sC["cat"]
    a = [roc_auc_score(y[cc][te], make_model(m, sC).fit(df[cc].iloc[tr][cols], y[cc][tr])
                       .predict_proba(df[cc].iloc[te][cols])[:, 1]) for tr, te in cvc.split(df[cc], y[cc])]
    sens[f"casos_completos | {m}"] = dict(n=int(cc.sum()), auc_media=float(np.mean(a)), auc_de=float(np.std(a, ddof=1)))
# 5b. Hiperparámetros ajustados con validación cruzada anidada (5 repeticiones)
grids = {"Regresión logística": {"clf__C": [0.01, 0.1, 1, 10, 100]},
         "Random forest": {"clf__min_samples_leaf": [1, 5, 10, 20], "clf__max_features": ["sqrt", 0.5]}}
for m in MODELS:
    cols = sC["num"] + sC["bin"] + sC["cat"]
    a = []
    for tr, te in splits[:5 * N_SPLITS]:
        gs = GridSearchCV(make_model(m, sC), grids[m], scoring="roc_auc",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1)
        gs.fit(df.iloc[tr][cols], y[tr])
        a.append(roc_auc_score(y[te], gs.predict_proba(df.iloc[te][cols])[:, 1]))
    sens[f"anidada | {m}"] = dict(auc_media=float(np.mean(a)), auc_de=float(np.std(a, ddof=1)), particiones=len(a))
json.dump(sens, open(os.path.join(OUT, "sensibilidad.json"), "w"), indent=2, ensure_ascii=False)

# Matriz de confusión agregada (umbral 0,5; 1.ª repetición) para los modelos completos
conf = {}
for m in MODELS:
    p = oof[f"{m} | {C}"][0]
    conf[m] = confusion_matrix(y, (p >= 0.5).astype(int)).tolist()  # [[TN, FP],[FN, TP]]
json.dump(conf, open(os.path.join(OUT, "matrices_confusion.json"), "w"), indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- 6. Figuras
COL = {"Regresión logística": BLUE, "Random forest": ORANGE}
LAB = {"num": None}

# Fig. 1: AUC por configuración (media e IC95 % del AUC agregado por repetición)
fig, ax = plt.subplots(figsize=(6.4, 3.2))
ypos = 0
ticks, tl = [], []
for sname in [K, C]:
    for m in MODELS:
        r = summ[(summ.modelo == m) & (summ.variables == sname)].iloc[0]
        a = fm[(fm.modelo == m) & (fm.variables == sname)]["auc"]
        lo, hi = np.percentile(a, [2.5, 97.5])
        ax.plot([lo, hi], [ypos, ypos], color=COL[m], lw=2, solid_capstyle="round")
        ax.plot(a.mean(), ypos, "o", color=COL[m], ms=8, mec="white", mew=2)
        ax.text(hi + 0.008, ypos, f"{a.mean():.3f}", va="center", color=INK, fontsize=9)
        ticks.append(ypos); tl.append(f"{m}\n{sname}")
        ypos += 1
    ypos += 0.6
ax.set_yticks(ticks); ax.set_yticklabels(tl, fontsize=8.5); ax.invert_yaxis()
ax.set_xlabel("AUC-ROC en las particiones de prueba (media; barra = percentiles 2,5-97,5 de 100 particiones)")
ax.set_xlim(0.5, 1.0); ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(FIG, "fig1_auc_modelos.png")); plt.close(fig)

# Fig. 2: Curvas ROC (predicciones fuera de partición, 1.ª repetición), conjunto completo vs clásico
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
for ax, sname in zip(axes, [K, C]):
    for m in MODELS:
        p = oof[f"{m} | {sname}"][0]
        fpr, tpr, _ = roc_curve(y, p)
        ax.plot(fpr, tpr, color=COL[m], lw=2, label=f"{m} (AUC {roc_auc_score(y, p):.3f})")
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.set_title(f"Variables: {sname}", fontsize=10, color=INK)
    ax.set_xlabel("1 - especificidad"); ax.legend(loc="lower right", fontsize=8, frameon=False)
    ax.set_aspect("equal")
axes[0].set_ylabel("Sensibilidad")
fig.savefig(os.path.join(FIG, "fig2_curvas_roc.png")); plt.close(fig)

# Fig. 3: Calibración (deciles de riesgo predicho, predicciones agregadas de las 20 repeticiones)
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6), sharey=True)
for ax, m in zip(axes, MODELS):
    P = oof[f"{m} | {C}"]
    p_all, y_all = P.ravel(), np.tile(y, N_REPEATS)
    q = pd.qcut(p_all, 10, labels=False, duplicates="drop")
    g = pd.DataFrame({"p": p_all, "y": y_all, "q": q}).groupby("q").mean()
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--", label="Calibración perfecta")
    ax.plot(g["p"], g["y"], "-o", color=COL[m], lw=2, ms=6, mec="white", mew=1.5, label="Observado por decil")
    r = summ[(summ.modelo == m) & (summ.variables == C)].iloc[0]
    ax.set_title(f"{m}\npendiente {r.cal_pendiente:.2f}; intercepto {r.cal_intercepto:.2f}", fontsize=9.5, color=INK)
    ax.set_xlabel("Probabilidad predicha"); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.set_aspect("equal")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
axes[0].set_ylabel("Proporción observada con enfermedad")
fig.savefig(os.path.join(FIG, "fig3_calibracion.png")); plt.close(fig)

# Fig. 4: Odds ratios (forest plot, escala log)
nice = {"edad": "Edad (por DE)", "pas_reposo": "PAS en reposo (por DE)", "colesterol": "Colesterol (por DE)",
        "fc_max": "FC máxima (por DE)", "depresion_st": "Depresión del ST (por DE)", "n_vasos": "N.º vasos (por DE)",
        "sexo_varon": "Sexo varón", "glucemia_120": "Glucemia > 120 mg/dl", "angina_esfuerzo": "Angina de esfuerzo"}
lab = [nice.get(v, v.replace("tipo_dolor_", "Dolor: ").replace("ecg_reposo_", "ECG: ")
                .replace("pendiente_st_", "Pendiente ST: ").replace("talio_", "Talio: ")) for v in orr.variable]
o = orr.assign(lab=lab).sort_values("OR")
fig, ax = plt.subplots(figsize=(6.4, 5.2))
yy = np.arange(len(o))
ax.hlines(yy, o.IC95_inf, o.IC95_sup, color=BLUE, lw=2)
ax.plot(o.OR, yy, "o", color=BLUE, ms=7, mec="white", mew=1.5)
ax.axvline(1, color=INK2, lw=1, ls="--")
ax.set_xscale("log"); ax.set_yticks(yy); ax.set_yticklabels(o.lab, fontsize=8.5)
ax.set_xlabel("Odds ratio (IC 95 %), escala logarítmica"); ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(FIG, "fig4_odds_ratios.png")); plt.close(fig)

# Fig. 5: Importancia por permutación (RF)
nice2 = {**{k: v.replace(" (por DE)", "") for k, v in nice.items()}, "tipo_dolor": "Tipo de dolor torácico",
         "ecg_reposo": "ECG en reposo", "pendiente_st": "Pendiente del ST", "talio": "Gammagrafía con talio"}
d5 = impdf.sort_values("importancia")
fig, ax = plt.subplots(figsize=(6.4, 4.2))
ax.barh([nice2[v] for v in d5.variable], d5.importancia, xerr=d5.de, color=ORANGE, height=0.6,
        error_kw=dict(ecolor=INK2, lw=1))
ax.set_xlabel("Descenso medio del AUC al permutar la variable"); ax.grid(axis="y", visible=False)
fig.savefig(os.path.join(FIG, "fig5_importancia_rf.png")); plt.close(fig)


# ---------------------------------------------------------------- 7. Análisis exploratorio (EDA)
EDA_NUM = {"edad": "Edad (años)", "pas_reposo": "PAS en reposo (mmHg)", "colesterol": "Colesterol (mg/dl)",
           "fc_max": "FC máxima (lpm)", "depresion_st": "Depresión del ST (mm)"}
fig, axes = plt.subplots(2, 3, figsize=(9, 5.4))
for ax, (v, lab) in zip(axes.ravel(), EDA_NUM.items()):
    bins = np.histogram_bin_edges(df[v].dropna(), bins=15)
    ax.hist(df.loc[y == 0, v], bins=bins, color=BLUE, alpha=0.6, label="Sin enfermedad")
    ax.hist(df.loc[y == 1, v], bins=bins, color=ORANGE, alpha=0.6, label="Con enfermedad")
    ax.set_title(lab, fontsize=9.5, color=INK); ax.grid(axis="x", visible=False)
ax = axes.ravel()[-1]
ax.bar(["Sin enfermedad", "Con enfermedad"], [(y == 0).sum(), (y == 1).sum()], color=[BLUE, ORANGE], width=0.6)
ax.set_title("Variable objetivo (n)", fontsize=9.5, color=INK); ax.grid(axis="x", visible=False)
axes.ravel()[0].legend(fontsize=7.5, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "eda1_distribuciones.png")); plt.close(fig)

EDA_CAT = {"sexo_varon": "Sexo (1 = varón)", "tipo_dolor": "Tipo de dolor torácico", "glucemia_120": "Glucemia > 120",
           "ecg_reposo": "ECG en reposo", "angina_esfuerzo": "Angina de esfuerzo", "pendiente_st": "Pendiente del ST",
           "n_vasos": "N.º de vasos", "talio": "Gammagrafía con talio"}
fig, axes = plt.subplots(2, 4, figsize=(10, 5.4), sharey=True)
for ax, (v, lab) in zip(axes.ravel(), EDA_CAT.items()):
    g = pd.DataFrame({"x": df[v].astype(str), "y": y}).groupby("x")["y"].agg(["mean", "size"])
    ax.bar(g.index, 100 * g["mean"], color=ORANGE, width=0.6)
    for i, (m_, n_) in enumerate(zip(g["mean"], g["size"])):
        ax.text(i, 100 * m_ + 2, f"n={n_}", ha="center", fontsize=7, color=INK2)
    ax.set_title(lab, fontsize=9, color=INK); ax.tick_params(axis="x", labelsize=7, rotation=30)
    ax.set_ylim(0, 105); ax.grid(axis="x", visible=False)
axes[0, 0].set_ylabel("% con enfermedad"); axes[1, 0].set_ylabel("% con enfermedad")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "eda2_categoricas.png")); plt.close(fig)

cor_cols = ["edad", "sexo_varon", "pas_reposo", "colesterol", "glucemia_120", "fc_max", "angina_esfuerzo",
            "depresion_st", "n_vasos"]
cm_ = pd.concat([df[cor_cols], pd.Series(y, name="enfermedad")], axis=1).corr(method="spearman")
cm_.round(3).to_csv(os.path.join(OUT, "correlaciones_spearman.csv"))
fig, ax = plt.subplots(figsize=(6.4, 5.4))
im = ax.imshow(cm_.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(cm_))); ax.set_xticklabels(cm_.columns, rotation=45, ha="right", fontsize=8)
ax.set_yticks(range(len(cm_))); ax.set_yticklabels(cm_.columns, fontsize=8); ax.grid(False)
for i in range(len(cm_)):
    for j in range(len(cm_)):
        ax.text(j, i, f"{cm_.values[i, j]:.2f}", ha="center", va="center", fontsize=6.5,
                color="white" if abs(cm_.values[i, j]) > 0.5 else INK)
fig.colorbar(im, ax=ax, shrink=0.8, label="Correlación de Spearman")
fig.savefig(os.path.join(FIG, "eda3_correlaciones.png")); plt.close(fig)

# ---------------------------------------------------------------- 8. Optimización del umbral de decisión
P_lr = oof[f"Regresión logística | {C}"]
umb = []
for t in [0.2, 0.3, 0.4, 0.5, 0.6]:
    se = np.mean([((P_lr[r] >= t) & (y == 1)).sum() / (y == 1).sum() for r in range(N_REPEATS)])
    sp = np.mean([((P_lr[r] < t) & (y == 0)).sum() / (y == 0).sum() for r in range(N_REPEATS)])
    umb.append(dict(umbral=t, sensibilidad=se, especificidad=sp, youden=se + sp - 1))
fpr, tpr, thr = roc_curve(np.tile(y, N_REPEATS), P_lr.ravel())
k = np.argmax(tpr - fpr)
umb.append(dict(umbral=float(thr[k]), sensibilidad=float(tpr[k]), especificidad=float(1 - fpr[k]),
                youden=float(tpr[k] - fpr[k]), nota="óptimo de Youden"))
pd.DataFrame(umb).to_csv(os.path.join(OUT, "umbrales_rl_completo.csv"), index=False)

# Hiperparámetros elegidos en la validación anidada (optimización)
best = {m: [] for m in MODELS}
for m in MODELS:
    cols = sC["num"] + sC["bin"] + sC["cat"]
    for tr, te in splits[:N_SPLITS]:
        gs = GridSearchCV(make_model(m, sC), grids[m], scoring="roc_auc",
                          cv=StratifiedKFold(5, shuffle=True, random_state=SEED), n_jobs=-1).fit(df.iloc[tr][cols], y[tr])
        best[m].append({k_: (v_ if not isinstance(v_, np.generic) else v_.item()) for k_, v_ in gs.best_params_.items()})
json.dump(best, open(os.path.join(OUT, "hiperparametros_optimos.json"), "w"), indent=2, ensure_ascii=False)

# ---------------------------------------------------------------- 9. Simulación de uso
import joblib
cols = sC["num"] + sC["bin"] + sC["cat"]
final = make_model("Regresión logística", sC).fit(df[cols], y)
joblib.dump({"modelo": final, "columnas": cols}, os.path.join(BASE, "modelo_final.joblib"))
ejemplos = pd.DataFrame([
    dict(caso="A: mujer, 45 años, pruebas normales", edad=45, sexo_varon=0, tipo_dolor="no anginoso", pas_reposo=120,
         colesterol=210, glucemia_120=0, ecg_reposo="normal", fc_max=170, angina_esfuerzo=0, depresion_st=0.0,
         pendiente_st="ascendente", n_vasos=0, talio="normal"),
    dict(caso="B: varón, 58 años, ergometría dudosa", edad=58, sexo_varon=1, tipo_dolor="atípica", pas_reposo=135,
         colesterol=245, glucemia_120=0, ecg_reposo="HVI", fc_max=145, angina_esfuerzo=0, depresion_st=1.0,
         pendiente_st="plana", n_vasos=0, talio="normal"),
    dict(caso="C: varón, 63 años, pruebas alteradas", edad=63, sexo_varon=1, tipo_dolor="asintomático", pas_reposo=145,
         colesterol=260, glucemia_120=1, ecg_reposo="HVI", fc_max=125, angina_esfuerzo=1, depresion_st=2.5,
         pendiente_st="plana", n_vasos=2, talio="defecto reversible"),
])
ejemplos["probabilidad_enfermedad"] = final.predict_proba(ejemplos[cols])[:, 1]
ejemplos.to_csv(os.path.join(OUT, "simulacion_pacientes_ficticios.csv"), index=False)

meta = dict(n=int(len(y)), n_enfermos=int(y.sum()), n_sanos=int((y == 0).sum()), faltantes=missing,
            n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=SEED,
            versiones=dict(sklearn=__import__("sklearn").__version__, statsmodels=sm.__version__,
                           pandas=pd.__version__, numpy=np.__version__))
json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=2, ensure_ascii=False)
print(summ.round(3).to_string()); print(json.dumps(comps, indent=1)); print(json.dumps(sens, indent=1))
print(orr.round(3).to_string()); print(impdf.round(4).to_string()); print(conf); print(meta)
