# -*- coding: utf-8 -*-
"""Pas 5: entrenament i comparació de models.

Decisions per evitar data leakage:
  - Separació TEMPORAL: train = 2011-2021, test = 2022-2024. Volem predir incendis futurs,
    i barrejar anys a l'atzar faria que el model veiés "el futur".
  - Validació creuada agrupada per ANY (GroupKFold): els incendis del mateix dia comparteixen
    la mateixa meteo; si n'hi hagués uns al train i altres a la validació, el model
    tindria avantatge.
  - Imputació, escalat i one-hot dins del Pipeline: s'ajusten només amb el train de cada fold.
  - Les variables són les escollides a 04_seleccio_variables.py (també només amb el train).
  - El llindar de decisió es tria amb les prediccions de validació creuada del TRAIN, mai mirant
    el test. Comparem dos criteris: l'índex de Youden i un criteri operatiu (recall mínim).
  - El test només es fa servir una vegada, al final, per a tots els models.

Desbalanceig (11 % d'incendis grans): class_weight="balanced" (els exemples reals de la classe
minoritària pesen més) + elecció del llindar. No es generen dades sintètiques.

Models: 2 baselines (Dummy i regla del 30 dels bombers) + regressió logística, arbre de decisió,
Random Forest i Gradient Boosting. Per saber si les diferències entre models són reals, fem un
bootstrap APARELLAT de la diferència de PR-AUC al test.
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, confusion_matrix,
                             precision_recall_curve, recall_score, precision_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, MODELS, RANDOM_STATE, RECALL_MINIM
from features import TARGET, variables_escollides
from modelatge import (NOM_ARBRE, NOM_CAT, NOM_ENS, NOM_ET, NOM_GB, NOM_LGBM, NOM_LR, NOM_REGLA,
                       NOM_RF, NOM_SPLINE_LR, ajusta_i_avalua, bootstrap_aparellat, crea_models,
                       taula_llindars)

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 220)
sns.set_theme(style="whitegrid")

VARS = variables_escollides()
FEATURES = VARS["features"]
CRITERI = f"Recall >= {RECALL_MINIM:.0%}"

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
train = df[df["any"] <= ANY_FI_TRAIN].reset_index(drop=True)
test = df[df["any"] > ANY_FI_TRAIN].reset_index(drop=True)
X_train, y_train, groups = train[FEATURES], train[TARGET], train["any"]
X_test, y_test = test[FEATURES], test[TARGET]

print(f"Variables: {VARS['variant']} ({len(FEATURES)} columnes)")
print(f"Train {train['any'].min()}-{train['any'].max()}: {len(train)} incendis, {y_train.mean():.1%} grans")
print(f"Test  {test['any'].min()}-{test['any'].max()}: {len(test)} incendis, {y_test.mean():.1%} grans")

models = crea_models(VARS["numeriques"], VARS["categoriques"])
res, prob_test, prob_oof, ajustats = ajusta_i_avalua(models, X_train, y_train, groups, X_test, y_test)
res.to_csv(MODELS / "resultats_models.csv", index=False)

cols = ["Model", "ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "% alertes", "Brier", "Llindar"]
for criteri in ["Youden", CRITERI]:
    for conjunt in ["CV train", "Test"]:
        sub = res[(res["Conjunt"] == conjunt) & res["Criteri llindar"].isin([criteri, "0,5"])]
        print(f"\n=== {conjunt} | llindar: {criteri} ===")
        print(sub[cols].round(3).to_string(index=False))

# El millor model es tria amb la validació creuada del train (PR-AUC), no amb el test
cv_res = res[(res["Conjunt"] == "CV train") & ~res["Model"].str.startswith("Baseline")]
millor = cv_res.sort_values("PR-AUC", ascending=False).iloc[0]["Model"]


def fila(model, conjunt, criteri=CRITERI):
    return res[(res["Model"] == model) & (res["Conjunt"] == conjunt) & (res["Criteri llindar"] == criteri)].iloc[0]


llindar_millor = float(fila(millor, "Test")["Llindar"])
llindar_youden_millor = float(fila(millor, "Test", "Youden")["Llindar"])
print(f"\nModel escollit (millor PR-AUC a la validació creuada): {millor}")

# --- Llindar operatiu: de Youden al criteri de recall mínim ----------------------------------------
print("\n=== Punts d'operació del model escollit (prediccions OOF del train) ===")
p_oof, p_te = prob_oof[millor], prob_test[millor]
graella = np.quantile(p_oof, np.linspace(0.30, 0.95, 14))
punts = taula_llindars(y_train, p_oof, sorted(set(graella) | {llindar_youden_millor, llindar_millor}))
print(punts.round(3).to_string(index=False))
print(f"\nCriteri operatiu: llindar més alt amb recall OOF >= {RECALL_MINIM:.0%} -> {llindar_millor:.3f}")
print("Efecte al test:")
for nom_crit, thr in [("Youden", llindar_youden_millor), (CRITERI, llindar_millor)]:
    r = fila(millor, "Test", nom_crit)
    print(f"  {nom_crit:14s} llindar {thr:.3f}: recall {r['Recall']:.1%}, precisió {r['Precision']:.1%}, "
          f"alertes {r['% alertes']:.1%}, F1 {r['F1']:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
ts = np.linspace(np.quantile(p_oof, 0.02), np.quantile(p_oof, 0.99), 200)
corba = taula_llindars(y_train, p_oof, ts)
for col, color in [("Recall", "#c44e52"), ("Precision", "#4c72b0"), ("% alertes", "#55a868")]:
    axes[0].plot(corba["Llindar"], corba[col], color=color, label=col)
for thr, estil, etiqueta in [(llindar_youden_millor, ":", "Youden"), (llindar_millor, "--", CRITERI)]:
    axes[0].axvline(thr, color="k", ls=estil, label=f"{etiqueta} ({thr:.2f})")
axes[0].set(xlabel="Llindar de la puntuació", ylabel="Proporció",
            title=f"{millor}: recall, precisió i alertes segons el llindar (OOF train)")
axes[0].legend(fontsize=8)
for y, p, nom_conj, color in [(y_train, p_oof, "OOF train", "#8172b2"), (y_test, p_te, "Test", "#dd8452")]:
    prec, rec, _ = precision_recall_curve(y, p)
    axes[1].plot(rec, prec, color=color, label=f"{nom_conj} (PR-AUC {average_precision_score(y, p):.2f})")
    for thr, marcador, etiqueta in [(llindar_youden_millor, "o", "Youden"), (llindar_millor, "s", CRITERI)]:
        pred = p >= thr
        axes[1].scatter(recall_score(y, pred), precision_score(y, pred), marker=marcador, s=80, color=color,
                        edgecolor="k", zorder=3, label=f"{etiqueta} ({nom_conj})")
axes[1].axhline(y_test.mean(), color="grey", ls="--", lw=1, label="Atzar (proporció de grans)")
axes[1].set(xlabel="Recall", ylabel="Precisió", title="Corba precisió-recall amb els punts d'operació")
axes[1].legend(fontsize=7)
plt.tight_layout()
plt.savefig(FIGURES / "18_llindar_operatiu.png", dpi=150)
plt.close()

# --- Experiment: validació creuada aleatòria vs agrupada per anys -------------------------------
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
p_rand = cross_val_predict(clone(ajustats[millor]), X_train, y_train, cv=skf, method="predict_proba")[:, 1]
print("\n=== Efecte del tipus de validació creuada (millor model) ===")
print(f"KFold aleatori      PR-AUC={average_precision_score(y_train, p_rand):.3f}  "
      f"ROC-AUC={roc_auc_score(y_train, p_rand):.3f}")
print(f"GroupKFold per anys PR-AUC={average_precision_score(y_train, p_oof):.3f}  "
      f"ROC-AUC={roc_auc_score(y_train, p_oof):.3f}")
test_anys = f"{test['any'].min()}-{test['any'].max()}"
print(f"Test {test_anys}      PR-AUC={average_precision_score(y_test, p_te):.3f}  "
      f"ROC-AUC={roc_auc_score(y_test, p_te):.3f}")

# --- Bootstrap: interval de confiança de cada model i diferències APARELLADES ---------------------
yt = y_test.to_numpy()
rng = np.random.default_rng(RANDOM_STATE)
mostres = [idx for idx in (rng.integers(0, len(yt), len(yt)) for _ in range(1000)) if yt[idx].sum() > 0]
print("\n=== Interval de confiança del 95 % de la PR-AUC al test (bootstrap, 1000 mostres) ===")
for m in [NOM_ENS, NOM_LGBM, NOM_CAT, NOM_ET, NOM_RF, NOM_GB, NOM_SPLINE_LR, NOM_LR, NOM_ARBRE, NOM_REGLA]:
    if m not in prob_test:
        continue
    v = [average_precision_score(yt[i], prob_test[m][i]) for i in mostres]
    print(f"{m:32s} {average_precision_score(yt, prob_test[m]):.3f}  "
          f"[{np.percentile(v, 2.5):.3f} - {np.percentile(v, 97.5):.3f}]")

parelles = [(millor, NOM_LR), (millor, NOM_GB), (millor, NOM_RF),
            (millor, NOM_LGBM), (millor, NOM_CAT), (millor, NOM_REGLA), (NOM_LR, NOM_REGLA)]
parelles = list(dict.fromkeys(p for p in parelles if p[0] != p[1] and p[0] in prob_test and p[1] in prob_test))
boot = bootstrap_aparellat(yt, prob_test, parelles)
boot.to_csv(MODELS / "bootstrap_aparellat.csv", index=False)
print("\n=== Bootstrap APARELLAT de la diferència de PR-AUC al test (A - B) ===")
print(boot.round(3).to_string(index=False))
print("Interpretació: si l'IC95 de la diferència inclou el 0, no podem dir que un model sigui millor que l'altre.")

fig, ax = plt.subplots(figsize=(10, 4.5))
etiquetes = [f"{a}  vs  {b}" for a, b in zip(boot["Model A"], boot["Model B"])]
yy = np.arange(len(boot))[::-1]
signif = (boot["IC95 inf"] > 0) | (boot["IC95 sup"] < 0)
ax.errorbar(boot["Diferència (A - B)"], yy,
            xerr=[boot["Diferència (A - B)"] - boot["IC95 inf"], boot["IC95 sup"] - boot["Diferència (A - B)"]],
            fmt="none", ecolor="grey", capsize=4)
ax.scatter(boot["Diferència (A - B)"], yy, c=np.where(signif, "#c44e52", "#4c72b0"), s=60, zorder=3)
ax.axvline(0, color="k", lw=1)
ax.set_yticks(yy)
ax.set_yticklabels(etiquetes, fontsize=9)
ax.set_xlabel("Diferència de PR-AUC al test (A - B), IC95 per bootstrap aparellat")
ax.set_title("Són diferents els models? (vermell = l'interval no inclou el 0)")
plt.tight_layout()
plt.savefig(FIGURES / "20_bootstrap_aparellat.png", dpi=150)
plt.close()

# --- Figures -------------------------------------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for nom, p in prob_test.items():
    fpr, tpr, _ = roc_curve(y_test, p)
    prec, rec, _ = precision_recall_curve(y_test, p)
    estil = "--" if nom.startswith("Baseline") else "-"
    axes[0].plot(fpr, tpr, estil, label=f"{nom} ({roc_auc_score(y_test, p):.2f})")
    # El Dummy dona la mateixa puntuació a tothom: la seva corba PR és la línia horitzontal
    if not nom.startswith("Baseline: Dummy"):
        axes[1].plot(rec, prec, estil, label=f"{nom} ({average_precision_score(y_test, p):.2f})")
axes[0].set(xlabel="Falsos positius (FPR)", ylabel="Recall (TPR)", title=f"Corba ROC (test {test_anys})")
axes[1].axhline(y_test.mean(), color="grey", ls="--",
                label=f"Baseline: Dummy (proporció) ({y_test.mean():.2f})")
axes[1].set(xlabel="Recall", ylabel="Precision", title=f"Corba Precision-Recall (test {test_anys})")
for ax in axes:
    ax.legend(fontsize=8, loc="best")
plt.tight_layout()
plt.savefig(FIGURES / "08_roc_pr_test.png", dpi=150)
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, nom in zip(axes, [NOM_REGLA, millor]):
    thr = float(fila(nom, "Test")["Llindar"])
    cm = confusion_matrix(y_test, (prob_test[nom] >= thr).astype(int))
    ConfusionMatrixDisplay(cm, display_labels=["Conat", "Gran"]).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(f"{nom}\n(llindar {thr:.2f}, criteri {CRITERI})")
    ax.grid(False)
plt.tight_layout()
plt.savefig(FIGURES / "09_matrius_confusio.png", dpi=150)
plt.close()

test_res = (res[(res["Conjunt"] == "Test") & res["Criteri llindar"].isin([CRITERI, "0,5"])]
            .set_index("Model")[["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1"]])
test_res.plot.barh(figsize=(10, 6), width=0.8)
plt.title(f"Comparació de models al test ({test_anys}), llindar: {CRITERI}")
plt.xlim(0, 1)
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(FIGURES / "10_comparacio_models.png", dpi=150)
plt.close()

# --- Guardar -------------------------------------------------------------------------------------
pd.DataFrame({"data": test["data"], "comarca": test["comarca"], "municipi": test["municipi"],
              "ha_forestal": test["ha_forestal"], "y": y_test,
              **{f"p_{k}": v for k, v in prob_test.items()}}).to_csv(
    DATA_PROCESSED / "prediccions_test.csv", index=False)

joblib.dump(ajustats[millor], MODELS / "model_avaluat.joblib")
joblib.dump({k: v for k, v in ajustats.items() if not k.startswith("Baseline")}, MODELS / "models_ajustats.joblib")

# Per al producte reentrenem el model escollit amb TOTS els anys, amb els mateixos
# hiperparàmetres i el mateix llindar. La seva avaluació honesta és la del test anterior.
model_prod = clone(ajustats[millor]).fit(df[FEATURES], df[TARGET])
joblib.dump(model_prod, MODELS / "model_produccio.joblib")

test_millor = fila(millor, "Test")
meta = {"model": millor, "llindar": llindar_millor, "llindar_youden": llindar_youden_millor,
        "criteri_llindar": CRITERI, "variables": VARS["variant"], "features": FEATURES,
        "numeriques": VARS["numeriques"], "categoriques": VARS["categoriques"],
        "train_anys": f"{train['any'].min()}-{train['any'].max()}",
        "test_anys": f"{test['any'].min()}-{test['any'].max()}",
        "proporcio_grans": float(df[TARGET].mean()),
        "test": {k: float(test_millor[k]) for k in ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1",
                                                    "% alertes", "Brier"]}}
(MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nModels i resultats guardats a", MODELS)
