# -*- coding: utf-8 -*-
"""Pas 7: interpretació del model i anàlisi d'errors.

  1. Coeficients de la regressió logística (quines variables pugen o baixen el risc).
  2. Permutation importance al test: quanta PR-AUC es perd si desordenem cada variable.
  3. Comparació d'importàncies entre la regressió logística i el Gradient Boosting:
     fan servir la mateixa informació o cada model ha après coses diferents?
  4. Dependència parcial: com canvia la probabilitat amb la humitat, la temperatura, el vent...
  5. Què ha après el model comparat amb la "regla del 30" (mapa temperatura x humitat).
  6. Anàlisi d'errors: els incendis més grans del test, i quins no hem detectat.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.inspection import PartialDependenceDisplay, permutation_importance

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, MODELS, RANDOM_STATE
from features import TARGET, nom
from modelatge import NOM_LR

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)

meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
FEATURES = meta["features"]
SUFIX = "_est" if "temp_max_est" in FEATURES else ""

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
test = df[df["any"] > ANY_FI_TRAIN].reset_index(drop=True)
X_test, y_test = test[FEATURES], test[TARGET]

model = joblib.load(MODELS / "model_avaluat.joblib")
ajustats = joblib.load(MODELS / "models_ajustats.joblib")
llindar = meta["llindar"]
print(f"Model: {meta['model']} | variables: {meta['variables']} | llindar {llindar:.3f} ({meta['criteri_llindar']})")

# 1. Coeficients (només si el model escollit és lineal)
clf = model.named_steps["clf"] if hasattr(model, "named_steps") else model
if hasattr(clf, "coef_"):
    noms = model.named_steps["pre"].get_feature_names_out()
    noms = [n.replace("num__", "").replace("cat__comarca_", "Comarca: ")
            .replace("infrequent_sklearn", "altres (< 30 incendis al train)") for n in noms]
    coefs = pd.Series(clf.coef_[0], index=[nom(n) for n in noms])
    print("\n=== Coeficients (variables estandarditzades; >0 augmenta el risc) ===")
    print(coefs.sort_values().round(3).to_string())

    es_comarca = coefs.index.str.startswith("Comarca")
    panells = [(coefs[~es_comarca], "Meteorologia, FWI, calendari i municipi")]
    if es_comarca.any():
        panells.append((coefs[es_comarca], "Comarca (respecte de la mitjana)"))
    fig, axes = plt.subplots(1, len(panells), figsize=(8 * len(panells), 7), squeeze=False)
    for ax, (sub, titol) in zip(axes[0], panells):
        sub = sub.sort_values()
        ax.barh(sub.index, sub.values, color=["#c44e52" if v > 0 else "#4c72b0" for v in sub.values])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(titol)
        ax.tick_params(axis="y", labelsize=8)
    plt.suptitle("Coeficients de la regressió logística (vermell = augmenta el risc, blau = el redueix)")
    plt.tight_layout()
    plt.savefig(FIGURES / "11_coeficients.png", dpi=150)
    plt.close()


# 2-3. Permutation importance al test (la comarca compta com una sola variable)
def importancia(m):
    perm = permutation_importance(m, X_test, y_test, scoring="average_precision",
                                  n_repeats=30, random_state=RANDOM_STATE, n_jobs=-1)
    return pd.DataFrame({"variable": [nom(f) for f in FEATURES],
                         "mitjana": perm.importances_mean, "std": perm.importances_std})


imp = importancia(model).sort_values("mitjana", ascending=False)
print("\n=== Permutation importance al test (pèrdua de PR-AUC) ===")
print(imp.round(4).to_string(index=False))

plt.figure(figsize=(9, 8))
plt.barh(imp["variable"], imp["mitjana"], xerr=imp["std"], color="#55a868")
plt.gca().invert_yaxis()
plt.xlabel("Pèrdua de PR-AUC en desordenar la variable")
test_anys = f"{test['any'].min()}-{test['any'].max()}"
plt.title(f"Permutation importance (test {test_anys}): {meta['model']}")
plt.tight_layout()
plt.savefig(FIGURES / "12_permutation_importance.png", dpi=150)
plt.close()

nom_best = meta["model"]
comp_models = [NOM_LR, nom_best] if nom_best != NOM_LR else [NOM_LR]
imps = {m: importancia(ajustats[m]).set_index("variable") for m in comp_models}
comp = pd.DataFrame({m: imps[m]["mitjana"] for m in imps})
comp["rang LR"] = comp[NOM_LR].rank(ascending=False).astype(int)
comp["rang millor"] = comp[nom_best].rank(ascending=False).astype(int)
comp = comp.sort_values(nom_best, ascending=False)
rho = comp[NOM_LR].corr(comp[nom_best], method="spearman")
print(f"\n=== Importàncies: {NOM_LR} vs {nom_best} (correlació de rangs Spearman {rho:.2f}) ===")
print(comp.round(4).to_string())

fig, ax = plt.subplots(figsize=(10, 9))
yy = np.arange(len(comp))
ax.barh(yy - 0.2, comp[NOM_LR], height=0.4, color="#4c72b0", label=NOM_LR,
        xerr=imps[NOM_LR].loc[comp.index, "std"], error_kw={"lw": 0.8})
ax.barh(yy + 0.2, comp[nom_best], height=0.4, color="#dd8452", label=nom_best,
        xerr=imps[nom_best].loc[comp.index, "std"], error_kw={"lw": 0.8})
ax.set_yticks(yy)
ax.set_yticklabels(comp.index, fontsize=8)
ax.invert_yaxis()
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Pèrdua de PR-AUC al test en desordenar la variable")
ax.set_title(f"Quines variables fa servir cada model? (correlació de rangs {rho:.2f})")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / "21_importancies_lr_vs_gb.png", dpi=150)
plt.close()

# 4. Dependència parcial de les variables meteorològiques principals
candidates = ["hr_min", "temp_max", "vent_mitja", "balanc_hidric_30d", "ffmc", "dc", "isi", "pluja_90d"]
vars_pd = [c + SUFIX for c in candidates if c + SUFIX in FEATURES][:6]
fig, axes = plt.subplots(2, 3, figsize=(15, 8))
PartialDependenceDisplay.from_estimator(model, X_test, vars_pd, ax=axes.ravel()[:len(vars_pd)],
                                        grid_resolution=40, percentiles=(0.02, 0.98))
for ax, v in zip(axes.ravel(), vars_pd):
    ax.set_xlabel(nom(v))
    ax.set_ylabel("Puntuació mitjana")
plt.suptitle("Dependència parcial: efecte de cada variable sobre la puntuació d'incendi gran")
plt.tight_layout()
plt.savefig(FIGURES / "13_dependencia_parcial.png", dpi=150)
plt.close()

# 5. Mapa temperatura x humitat: el model redescobreix la regla del 30?
# Només movem la temperatura i la humitat del dia; la resta (incloent-hi el FWI) es manté com a l'incendi real.
base = X_test.copy()
temps = np.arange(10, 43, 1.0)
hums = np.arange(5, 81, 2.5)
mapa = np.zeros((len(hums), len(temps)))
for i, h in enumerate(hums):
    for j, t in enumerate(temps):
        base[f"hr_min{SUFIX}"], base[f"temp_max{SUFIX}"] = h, t
        mapa[i, j] = model.predict_proba(base)[:, 1].mean()
plt.figure(figsize=(9, 6))
plt.contourf(temps, hums, mapa, levels=20, cmap="YlOrRd")
plt.colorbar(label="Puntuació mitjana d'incendi gran")
plt.axvline(30, color="k", ls="--")
plt.axhline(30, color="k", ls="--")
plt.xlabel("Temperatura màxima (°C)")
plt.ylabel("Humitat mínima (%)")
plt.title("Què ha après el model (línies: regla del 30)")
plt.tight_layout()
plt.savefig(FIGURES / "14_mapa_temp_humitat.png", dpi=150)
plt.close()

# 6. Anàlisi d'errors
test["p"] = model.predict_proba(X_test)[:, 1]
test["alerta"] = (test["p"] >= llindar).astype(int)
cols_err = ["data", "comarca", "municipi", "ha_forestal", f"temp_max{SUFIX}", f"hr_min{SUFIX}",
            f"ratxa_max{SUFIX}", "fwi" + SUFIX, "p", "alerta"]
print("\n=== Els 10 incendis més grans del test: els hauríem detectat? ===")
grans_test = test.nlargest(10, "ha_forestal").assign(data=lambda d: d["data"].dt.date)
grans_test = grans_test[cols_err].rename(columns={f"{c}{SUFIX}": c for c in ["temp_max", "hr_min", "ratxa_max", "fwi"]})
print(grans_test.round(2).to_string(index=False))
grans_test.to_csv(DATA_PROCESSED / "grans_incendis_test.csv", index=False)

grans = test[test[TARGET] == 1]
print(f"\nIncendis grans detectats: {grans['alerta'].sum()} de {len(grans)} ({grans['alerta'].mean():.0%})")
for llindar_ha in [10, 100]:
    g = grans[grans["ha_forestal"] >= llindar_ha]
    print(f"  dels de >= {llindar_ha} ha: {g['alerta'].sum()} de {len(g)}")

print("\n=== Falsos negatius per mes (incendis grans no detectats) ===")
fn = grans[grans["alerta"] == 0]
print(pd.concat([fn["mes"].value_counts().rename("no detectats"),
                 grans["mes"].value_counts().rename("total grans")], axis=1)
      .fillna(0).astype(int).sort_index().to_string())

print("\n=== Falsos positius: conats amb alerta (cost: recursos mobilitzats de més) ===")
conats = test[test[TARGET] == 0]
print(f"{conats['alerta'].sum()} de {len(conats)} conats ({conats['alerta'].mean():.0%})")
print("\nFigures guardades a", FIGURES)
