# -*- coding: utf-8 -*-
"""Pas 9 (variant): objectiu més exigent, incendis >= LLINDAR_HA_VARIANT ha (10 ha per defecte).

Un incendi d'1 ha encara és relativament petit; els de >= 10 ha són els que requereixen un gran
desplegament. Repetim EXACTAMENT el mateix procediment que a 05_train_models.py (mateixes
variables, models, graelles, validació creuada per anys i criteri de llindar) canviant només
l'objectiu. No toca els fitxers del flux principal (objectiu d'1 ha).

També comprovem si cal un model específic: comparem-lo amb el model d'1 ha reutilitzat tal qual
per ordenar els incendis segons el risc de superar 10 ha.
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import average_precision_score, precision_recall_curve

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, LLINDAR_HA_VARIANT, MODELS, RECALL_MINIM
from features import variables_escollides
from modelatge import NOM_GB, NOM_LR, NOM_REGLA, NOM_RF, ajusta_i_avalua, bootstrap_aparellat, crea_models

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 220)
sns.set_theme(style="whitegrid")

VARS = variables_escollides()
FEATURES = VARS["features"]
CRITERI = f"Recall >= {RECALL_MINIM:.0%}"
NOM_1HA = "Model d'1 ha reutilitzat"

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
df["objectiu"] = (df["ha_forestal"] >= LLINDAR_HA_VARIANT).astype(int)
train = df[df["any"] <= ANY_FI_TRAIN].reset_index(drop=True)
test = df[df["any"] > ANY_FI_TRAIN].reset_index(drop=True)
X_train, y_train, groups = train[FEATURES], train["objectiu"], train["any"]
X_test, y_test = test[FEATURES], test["objectiu"]
print(f"Objectiu: incendi >= {LLINDAR_HA_VARIANT:g} ha | variables: {VARS['variant']}")
print(f"Train: {y_train.sum()} positius de {len(train)} ({y_train.mean():.1%}) | "
      f"Test: {y_test.sum()} de {len(test)} ({y_test.mean():.1%})")

res, prob_test, prob_oof, ajustats = ajusta_i_avalua(crea_models(VARS["numeriques"], VARS["categoriques"]),
                                                     X_train, y_train, groups, X_test, y_test)
res.to_csv(MODELS / f"resultats_variant_{LLINDAR_HA_VARIANT:g}ha.csv", index=False)

cols = ["Model", "ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "% alertes", "Brier", "Llindar"]
for conjunt in ["CV train", "Test"]:
    sub = res[(res["Conjunt"] == conjunt) & res["Criteri llindar"].isin([CRITERI, "0,5"])]
    print(f"\n=== {conjunt} | llindar: {CRITERI} ===")
    print(sub[cols].round(3).to_string(index=False))

cv_res = res[(res["Conjunt"] == "CV train") & ~res["Model"].str.startswith("Baseline")]
millor = cv_res.sort_values("PR-AUC", ascending=False).iloc[0]["Model"]
print(f"\nMillor model per a >= {LLINDAR_HA_VARIANT:g} ha (PR-AUC de validació creuada): {millor}")

# El model principal (entrenat per a >= 1 ha) també ordena els incendis: n'hi ha prou?
model_1ha = joblib.load(MODELS / "model_avaluat.joblib")
prob_test[NOM_1HA] = model_1ha.predict_proba(X_test)[:, 1]
print(f"{NOM_1HA}: PR-AUC al test per a >= {LLINDAR_HA_VARIANT:g} ha = "
      f"{average_precision_score(y_test, prob_test[NOM_1HA]):.3f}")

parelles = [(NOM_LR, NOM_GB), (NOM_GB, NOM_RF), (millor, NOM_REGLA), (millor, NOM_1HA)]
parelles = list(dict.fromkeys(p for p in parelles if p[0] != p[1]))
boot = bootstrap_aparellat(y_test.to_numpy(), prob_test, parelles)
boot.to_csv(MODELS / f"bootstrap_variant_{LLINDAR_HA_VARIANT:g}ha.csv", index=False)
print("\n=== Bootstrap aparellat de la diferència de PR-AUC al test (A - B) ===")
print(boot.round(3).to_string(index=False))

fig, ax = plt.subplots(figsize=(8, 6))
for nom, p in prob_test.items():
    if nom.startswith("Baseline: Dummy"):
        continue
    prec, rec, _ = precision_recall_curve(y_test, p)
    estil = "--" if nom.startswith("Baseline") or nom == NOM_1HA else "-"
    ax.plot(rec, prec, estil, label=f"{nom} ({average_precision_score(y_test, p):.2f})")
ax.axhline(y_test.mean(), color="grey", ls=":", label=f"Atzar ({y_test.mean():.2f})")
test_anys = f"{test['any'].min()}-{test['any'].max()}"
ax.set(xlabel="Recall", ylabel="Precisió",
       title=f"Variant >= {LLINDAR_HA_VARIANT:g} ha: corba precisió-recall al test {test_anys}")
ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES / "22_variant_10ha.png", dpi=150)
plt.close()

resum = {"llindar_ha": LLINDAR_HA_VARIANT, "millor_model": millor,
         "positius_train": int(y_train.sum()), "positius_test": int(y_test.sum()),
         "test": res[(res["Model"] == millor) & (res["Conjunt"] == "Test") & (res["Criteri llindar"] == CRITERI)]
         .iloc[0][["ROC-AUC", "PR-AUC", "Recall", "Precision", "% alertes", "Brier"]].astype(float).to_dict(),
         "pr_auc_test_model_1ha": float(average_precision_score(y_test, prob_test[NOM_1HA]))}
(MODELS / f"variant_{LLINDAR_HA_VARIANT:g}ha.json").write_text(json.dumps(resum, indent=2, ensure_ascii=False),
                                                               encoding="utf-8")
print("\nResultats de la variant guardats a", MODELS)
