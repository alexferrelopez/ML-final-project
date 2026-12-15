# -*- coding: utf-8 -*-
"""Pas 4: selecció de variables i experiment d'ablació de la comarca.

Comparem diversos conjunts de variables (features.CONJUNTS), cadascun AMB i SENSE la comarca:
  A. Meteo comarcal (la versió 1 del projecte)
  B. A + índex FWI canadenc
  C. Meteo i FWI de l'estació XEMA més propera al municipi (en lloc de la mitjana comarcal)
  D/E. B/C + variables físiques del municipi (altitud, densitat de població, coordenades)

Per no fer trampa, la decisió es pren NOMÉS amb la validació creuada del train (GroupKFold per
anys) i amb dos models diferents (regressió logística i Gradient Boosting), perquè el conjunt
escollit no depengui d'un sol model. El test es mostra només a títol informatiu.

Criteri de selecció: regla d'"un error estàndard" (Breiman et al., 1984). Entre els conjunts
la PR-AUC dels quals està a menys d'un error estàndard del millor, triem el més simple
(menys columnes). Si treure la comarca no empitjora de manera apreciable, la traiem:
el model depèn menys de l'historial de registres de cada comarca.
"""

import json
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, MODELS, RANDOM_STATE
from features import CONJUNTS, TARGET, make_preprocessor
from modelatge import CV

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 220)
sns.set_theme(style="whitegrid")

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
train = df[df["any"] <= ANY_FI_TRAIN].reset_index(drop=True)
test = df[df["any"] > ANY_FI_TRAIN].reset_index(drop=True)
y_train, y_test, groups = train[TARGET], test[TARGET], train["any"]
n_comarques = (train["comarca"].value_counts() >= 30).sum() + 1  # columnes del one-hot (+ "altres")


def models(numeriques, categoriques):
    return {
        "LR": (Pipeline([("pre", make_preprocessor(numeriques, categoriques, scale=True)),
                         ("spl", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
                         ("clf", LogisticRegression(max_iter=5000))]),
               {"clf__C": [0.005, 0.02, 0.1]}),
        "GB": (Pipeline([("pre", make_preprocessor(numeriques, categoriques, scale=False, impute=False)),
                         ("clf", lgb.LGBMClassifier(n_estimators=250, learning_rate=0.02, num_leaves=15,
                                                    min_child_samples=40, subsample=0.8, subsample_freq=1,
                                                    colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                                                    random_state=RANDOM_STATE, verbose=-1, n_jobs=-1))]),
               {"clf__min_child_samples": [30, 50]}),
    }


files, per_fold = [], {}
n_splits = CV.get_n_splits(groups=groups)
for nom_conjunt, numeriques in CONJUNTS.items():
    for amb_comarca in [True, False]:
        categoriques = ["comarca"] if amb_comarca else []
        variant = f"{nom_conjunt} | {'amb' if amb_comarca else 'sense'} comarca"
        features = numeriques + categoriques
        fila = {"Variant": variant, "Conjunt": nom_conjunt, "Comarca": amb_comarca,
                "Columnes": len(numeriques) + (n_comarques if amb_comarca else 0)}
        folds = []
        for nom_model, (model, grid) in models(numeriques, categoriques).items():
            cerca = GridSearchCV(model, grid, scoring="average_precision", cv=CV, n_jobs=-1)
            cerca.fit(train[features], y_train, groups=groups)
            i = cerca.best_index_
            folds.append([cerca.cv_results_[f"split{k}_test_score"][i] for k in range(n_splits)])
            fila[f"CV PR-AUC {nom_model}"] = cerca.best_score_
            fila[f"Test PR-AUC {nom_model}"] = average_precision_score(
                y_test, cerca.best_estimator_.predict_proba(test[features])[:, 1])
        # Puntuació del conjunt a cada fold = mitjana dels dos models
        f = np.mean(folds, axis=0)
        per_fold[variant] = f
        fila["CV PR-AUC (mitjana)"] = f.mean()
        fila["Error estàndard"] = f.std(ddof=1) / np.sqrt(len(f))
        fila["Test PR-AUC (mitjana)"] = (fila["Test PR-AUC LR"] + fila["Test PR-AUC GB"]) / 2
        files.append(fila)
        print(f"{variant:55s} CV LR={fila['CV PR-AUC LR']:.3f} GB={fila['CV PR-AUC GB']:.3f} | "
              f"Test LR={fila['Test PR-AUC LR']:.3f} GB={fila['Test PR-AUC GB']:.3f}")

res = pd.DataFrame(files)

# Regla d'un error estàndard
millor = res.loc[res["CV PR-AUC (mitjana)"].idxmax()]
tall = millor["CV PR-AUC (mitjana)"] - millor["Error estàndard"]
candidats = res[res["CV PR-AUC (mitjana)"] >= tall].sort_values(["Columnes", "CV PR-AUC (mitjana)"],
                                                                 ascending=[True, False])
escollit = candidats.iloc[0]
res["Escollit"] = res["Variant"] == escollit["Variant"]
res.to_csv(MODELS / "ablacio_variables.csv", index=False)

print("\n=== Resum (ordenat per PR-AUC de validació creuada) ===")
cols = ["Variant", "Columnes", "CV PR-AUC LR", "CV PR-AUC GB", "CV PR-AUC (mitjana)", "Error estàndard",
        "Test PR-AUC LR", "Test PR-AUC GB"]
print(res.sort_values("CV PR-AUC (mitjana)", ascending=False)[cols].round(3).to_string(index=False))
print(f"\nMillor CV: {millor['Variant']} ({millor['CV PR-AUC (mitjana)']:.3f} ± {millor['Error estàndard']:.3f})")
print(f"Dins d'1 error estàndard (>= {tall:.3f}): {', '.join(candidats['Variant'])}")
print(f"ESCOLLIT (el més simple dins d'1 EE): {escollit['Variant']}")

print("\n=== Efecte de treure la comarca (diferència de PR-AUC, sense - amb) ===")
for nom_conjunt in CONJUNTS:
    amb = res[(res["Conjunt"] == nom_conjunt) & res["Comarca"]].iloc[0]
    sense = res[(res["Conjunt"] == nom_conjunt) & ~res["Comarca"]].iloc[0]
    print(f"{nom_conjunt:40s} CV {sense['CV PR-AUC (mitjana)'] - amb['CV PR-AUC (mitjana)']:+.3f} | "
          f"Test {sense['Test PR-AUC (mitjana)'] - amb['Test PR-AUC (mitjana)']:+.3f}")

nom_conjunt = escollit["Conjunt"]
seleccio = {"variant": escollit["Variant"], "conjunt": nom_conjunt,
            "numeriques": CONJUNTS[nom_conjunt], "categoriques": ["comarca"] if escollit["Comarca"] else [],
            "criteri": "Conjunt més simple a menys d'1 error estàndard de la millor PR-AUC de validació "
                       "creuada (GroupKFold per anys, mitjana de regressió logística i Gradient Boosting)"}
(MODELS / "variables_escollides.json").write_text(json.dumps(seleccio, indent=2, ensure_ascii=False),
                                                  encoding="utf-8")

# --- Figura ---------------------------------------------------------------------------------------
ordre = res.sort_values("CV PR-AUC (mitjana)")
fig, ax = plt.subplots(figsize=(11, 7))
y = np.arange(len(ordre))
colors = ["#c44e52" if c else "#4c72b0" for c in ordre["Comarca"]]
ax.barh(y, ordre["CV PR-AUC (mitjana)"], xerr=ordre["Error estàndard"], color=colors, alpha=0.8,
        label="Validació creuada (train, ± 1 EE)")
test_anys = f"{test['any'].min()}-{test['any'].max()}"
ax.scatter(ordre["Test PR-AUC (mitjana)"], y, color="k", marker="D", zorder=3, label=f"Test {test_anys} (informatiu)")
ax.axvline(tall, color="grey", ls="--", lw=1, label="Millor - 1 error estàndard")
ax.set_yticks(y)
ax.set_yticklabels([v + ("  << ESCOLLIT" if e else "") for v, e in zip(ordre["Variant"], ordre["Escollit"])],
                   fontsize=8)
ax.set_xlabel("PR-AUC (mitjana de regressió logística i Gradient Boosting)")
ax.set_xlim(0.15, max(ordre["Test PR-AUC (mitjana)"].max(), ordre["CV PR-AUC (mitjana)"].max()) + 0.04)
ax.set_title("Selecció de variables i ablació de la comarca (vermell = amb comarca, blau = sense)")
ax.legend(loc="lower right", fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES / "17_seleccio_variables.png", dpi=150)
plt.close()
print("\nVariables escollides guardades a", MODELS / "variables_escollides.json")
