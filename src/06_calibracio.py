# -*- coding: utf-8 -*-
"""Pas 6: calibració de les probabilitats del model escollit.

Amb class_weight="balanced" el model dona més pes als incendis grans i les seves puntuacions
queden inflades: de mitjana diu ~40 % quan la proporció real és ~11 %. Serveixen per ordenar
(PR-AUC, ROC-AUC) però no es poden llegir com a probabilitats. La calibració aprèn una funció
monòtona puntuació -> probabilitat real:
  - sigmoid (Platt): una corba logística de 2 paràmetres. Conserva l'ordre exacte.
  - isotonic: una funció esglaonada creixent. Més flexible, però necessita més dades.

Sense leakage:
  - El calibrador s'ajusta amb prediccions fora de fold calculades amb splits PER ANY
    precomputats (CalibratedClassifierCV amb cv = llista de splits de GroupKFold).
  - Per avaluar la calibració al train fem validació creuada NIUADA: a cada fold extern,
    el calibrador s'ajusta només amb els anys d'entrenament d'aquell fold.
  - El mètode (sigmoid o isotonic) es tria amb aquestes prediccions OOF.
  - El llindar calibrat és el llindar operatiu de 05 passat per la funció de calibració: les
    alertes són les mateixes, però ara el risc es llegeix com una probabilitat.
  - El test només s'usa per a l'avaluació final (Brier i diagrama de fiabilitat abans/després).
"""

import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import brier_score_loss, log_loss

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, MODELS
from features import TARGET
from modelatge import CV, metriques

warnings.filterwarnings("ignore", category=UserWarning)
pd.set_option("display.width", 200)
sns.set_theme(style="whitegrid")

meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
FEATURES = meta["features"]
model = joblib.load(MODELS / "model_avaluat.joblib")

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
train = df[df["any"] <= ANY_FI_TRAIN].reset_index(drop=True)
test = df[df["any"] > ANY_FI_TRAIN].reset_index(drop=True)
X_train, y_train, groups = train[FEATURES], train[TARGET].to_numpy(), train["any"].to_numpy()
X_test, y_test = test[FEATURES], test[TARGET].to_numpy()


def splits_per_any(grups):
    """Splits de GroupKFold precomputats: CalibratedClassifierCV no rep els grups directament."""
    return list(CV.split(np.zeros(len(grups)), groups=grups))


def calibrat(metode, X, y, grups):
    return CalibratedClassifierCV(clone(model), method=metode, cv=splits_per_any(grups),
                                  ensemble=False).fit(X, y)


# --- Validació creuada niuada: puntuació original vs calibrada (OOF) -----------------------------
metodes = ["sigmoid", "isotonic"]
p_oof = {"Sense calibrar": np.zeros(len(y_train)), **{m: np.zeros(len(y_train)) for m in metodes}}
for tr, va in CV.split(X_train, y_train, groups):
    p_oof["Sense calibrar"][va] = clone(model).fit(X_train.iloc[tr], y_train[tr]).predict_proba(X_train.iloc[va])[:, 1]
    for m in metodes:
        p_oof[m][va] = calibrat(m, X_train.iloc[tr], y_train[tr], groups[tr]).predict_proba(X_train.iloc[va])[:, 1]

print(f"Model: {meta['model']}  |  proporció real d'incendis grans al train: {y_train.mean():.3f}")
print("\n=== Calibració amb validació creuada niuada (train, OOF) ===")
taula = pd.DataFrame({nom: {"Brier": brier_score_loss(y_train, p), "Log-loss": log_loss(y_train, p),
                            "Probabilitat mitjana": p.mean()} for nom, p in p_oof.items()}).T
print(taula.round(4).to_string())
# Preferim sigmoid (estrictament monòtona, conserva exactament la PR-AUC) llevat que isotonic
# millori el Brier OOF en almenys 0.001 sense degradar la ordenació.
if taula.loc["isotonic", "Brier"] < taula.loc["sigmoid", "Brier"] - 0.001:
    metode = "isotonic"
else:
    metode = "sigmoid"
print(f"Mètode escollit: {metode}")

# --- Model final calibrat (train 2011-2021) i avaluació al test ----------------------------------
model_cal = calibrat(metode, X_train, y_train, groups)
p_test_raw = model.predict_proba(X_test)[:, 1]
p_test_cal = model_cal.predict_proba(X_test)[:, 1]


def llindar_calibrat(model_raw, model_cal, X_ref, llindar):
    """Passa el llindar de la puntuació original (triat a 05 amb el criteri operatiu) a l'escala
    calibrada interpolant sobre les prediccions del train (sense tocar el test). La calibració
    és monòtona, així que el model calibrat fa EXACTAMENT les mateixes alertes que l'original."""
    p_raw_ref = model_raw.predict_proba(X_ref)[:, 1]
    p_cal_ref = model_cal.predict_proba(X_ref)[:, 1]
    ordre = np.argsort(p_raw_ref)
    return float(np.interp(llindar, p_raw_ref[ordre], p_cal_ref[ordre]))


llindar_cal = llindar_calibrat(model, model_cal, X_train, meta["llindar"])
coincidencia = ((p_test_cal >= llindar_cal) == (p_test_raw >= meta["llindar"])).mean()
print(f"Llindar original {meta['llindar']:.3f} ({meta['criteri_llindar']}) -> llindar calibrat {llindar_cal:.3f}")
print(f"Alertes idèntiques entre el model original i el calibrat al test: {coincidencia:.1%}")
m_oof = metriques(y_train, p_oof[metode], llindar_cal)
print("Mètriques OOF (validació niuada) del model calibrat: " + ", ".join(f"{k} {v:.3f}" for k, v in m_oof.items()))
m_raw = metriques(y_test, p_test_raw, meta["llindar"])
m_cal = metriques(y_test, p_test_cal, llindar_cal)
test_anys = f"{test['any'].min()}-{test['any'].max()}"
print(f"\n=== Test {test_anys}: abans i després de calibrar ===")
print(pd.DataFrame({"Sense calibrar": m_raw, f"Calibrat ({metode})": m_cal}).round(4).to_string())
print(f"Probabilitat mitjana al test: sense calibrar {p_test_raw.mean():.3f}, calibrada {p_test_cal.mean():.3f}, "
      f"real {y_test.mean():.3f}")

# --- Diagrama de fiabilitat ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
for ax, (nom_conj, y, probs) in zip(axes[:2], [
        ("Train (OOF, validació niuada)", y_train, {"Sense calibrar": p_oof["Sense calibrar"],
                                                    f"Calibrat ({metode})": p_oof[metode]}),
        (f"Test {test_anys}", y_test, {"Sense calibrar": p_test_raw, f"Calibrat ({metode})": p_test_cal})]):
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Calibració perfecta")
    for (nom, p), color in zip(probs.items(), ["#c44e52", "#4c72b0"]):
        frac, mitj = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mitj, frac, marker="o", color=color, label=f"{nom} (Brier {brier_score_loss(y, p):.3f})")
    ax.set(xlabel="Probabilitat predita (mitjana del grup)", ylabel="Proporció real d'incendis grans",
           title=f"Diagrama de fiabilitat: {nom_conj}", xlim=(0, 1), ylim=(0, 1))
    ax.legend(fontsize=8)
axes[2].hist(p_test_raw, bins=40, alpha=0.6, color="#c44e52", label="Sense calibrar")
axes[2].hist(p_test_cal, bins=40, alpha=0.6, color="#4c72b0", label=f"Calibrat ({metode})")
axes[2].axvline(y_test.mean(), color="k", ls="--", label=f"Proporció real ({y_test.mean():.2f})")
axes[2].set(xlabel="Probabilitat predita", ylabel="Incendis del test", title="Distribució de les probabilitats")
axes[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig(FIGURES / "19_calibracio.png", dpi=150)
plt.close()

joblib.dump(model_cal, MODELS / "model_calibrat.joblib")
meta["calibracio"] = {
    "metode": metode, "llindar": llindar_cal,
    "brier_oof": {k: float(v) for k, v in taula["Brier"].items()},
    "cv_train": {k: float(m_oof[k]) for k in ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "% alertes", "Brier"]},
    "test": {k: float(m_cal[k]) for k in ["ROC-AUC", "PR-AUC", "Recall", "Precision", "F1", "% alertes", "Brier"]},
    "test_sense_calibrar_brier": float(m_raw["Brier"]),
}
(MODELS / "model_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
print("\nModel calibrat guardat a", MODELS / "model_calibrat.joblib")
