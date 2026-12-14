# -*- coding: utf-8 -*-
"""Peces comunes de modelatge: definició dels models, mètriques, llindars i bootstrap.

Les fan servir 05_train_models.py (objectiu >= 1 ha) i 09_variant_10ha.py (objectiu >= 10 ha),
així les dues anàlisis són exactament el mateix procediment amb un objectiu diferent.

El desbalanceig de classes es tracta de dues maneres, sense crear dades sintètiques:
  - class_weight="balanced": cada incendi gran real pesa més a la funció de pèrdua
    (pes inversament proporcional a la freqüència de la seva classe).
  - L'elecció del llindar de decisió amb un criteri operatiu (recall mínim), en lloc de 0,5.
"""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE, RECALL_MINIM
from features import Regla30, make_preprocessor

# Validació creuada agrupada per any: els incendis del mateix dia (i de la mateixa onada de calor)
# queden sempre al mateix fold.
CV = GroupKFold(n_splits=5)

NOM_LR = "Regressió logística"
NOM_ARBRE = "Arbre de decisió"
NOM_RF = "Random Forest"
NOM_GB = "Gradient Boosting"
NOM_ENS = "Ensemble (GB + RF)"
NOM_DUMMY = "Baseline: Dummy (proporció)"
NOM_REGLA = "Baseline: regla del 30"


def crea_models(numeriques, categoriques):
    """Els 2 baselines i els 4 models, cadascun amb la seva graella d'hiperparàmetres."""
    sufix = "_est" if "temp_max_est" in numeriques else ""

    def pre(scale):
        return make_preprocessor(numeriques, categoriques, scale=scale)

    return {
        NOM_DUMMY: (DummyClassifier(strategy="prior"), None),
        NOM_REGLA: (Regla30(sufix=sufix), None),
        NOM_LR: (
            Pipeline([("pre", pre(True)),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
        NOM_ARBRE: (
            Pipeline([("pre", pre(False)),
                      ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE))]),
            {"clf__max_depth": [3, 4, 5, 6, 8], "clf__min_samples_leaf": [20, 50, 100]},
        ),
        NOM_RF: (
            Pipeline([("pre", pre(False)),
                      ("clf", RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                                     n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__min_samples_leaf": [5, 10, 20, 40], "clf__max_features": ["sqrt", 0.5]},
        ),
        NOM_GB: (
            Pipeline([("pre", pre(False)),
                      ("clf", HistGradientBoostingClassifier(class_weight="balanced", max_iter=300,
                                                             random_state=RANDOM_STATE))]),
            {"clf__learning_rate": [0.02, 0.05, 0.1], "clf__max_depth": [2, 3, 4]},
        ),
        NOM_ENS: (
            Pipeline([("pre", pre(False)),
                      ("clf", VotingClassifier(
                          estimators=[
                              ("gb", HistGradientBoostingClassifier(
                                  class_weight="balanced", learning_rate=0.02, max_depth=2,
                                  max_iter=300, random_state=RANDOM_STATE)),
                              ("rf", RandomForestClassifier(
                                  n_estimators=500, class_weight="balanced_subsample",
                                  min_samples_leaf=15, max_features="sqrt",
                                  n_jobs=-1, random_state=RANDOM_STATE)),
                          ],
                          voting="soft",
                          weights=[0.6, 0.4],
                      ))]),
            None,
        ),
    }


def metriques(y, p, llindar):
    pred = (p >= llindar).astype(int)
    return {
        "ROC-AUC": roc_auc_score(y, p),
        "PR-AUC": average_precision_score(y, p),
        "Recall": recall_score(y, pred, zero_division=0),
        "Precision": precision_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "Accuracy": accuracy_score(y, pred),
        "% alertes": pred.mean(),
        # Brier: error quadràtic de la puntuació com a probabilitat (0 = perfecte). Mesura la calibració.
        "Brier": brier_score_loss(y, np.clip(p, 0, 1)),
    }


def llindar_youden(y, p):
    """Llindar que maximitza recall - taxa de falsos positius (índex de Youden)."""
    fpr, tpr, thr = roc_curve(y, p)
    return float(thr[np.argmax(tpr - fpr)])


def llindar_recall_minim(y, p, recall_minim=RECALL_MINIM):
    """Criteri operatiu: el llindar MÉS ALT que encara detecta com a mínim recall_minim dels
    incendis grans. Com més alt el llindar, menys alertes i més precisió."""
    prec, rec, thr = precision_recall_curve(y, p)
    valids = rec[:-1] >= recall_minim
    return float(thr[valids].max())


def taula_llindars(y, p, llindars):
    """Recall, precisió i % d'alertes per a cada llindar (per triar el punt d'operació)."""
    files = []
    for t in llindars:
        pred = p >= t
        files.append({"Llindar": t, "Recall": recall_score(y, pred, zero_division=0),
                      "Precision": precision_score(y, pred, zero_division=0), "% alertes": pred.mean()})
    return pd.DataFrame(files)


def ajusta_i_avalua(models, X_train, y_train, groups, X_test, y_test, verbose=True):
    """Per a cada model: cerca d'hiperparàmetres (GroupKFold per anys, PR-AUC), prediccions
    fora de fold (OOF) del train per triar els llindars, i avaluació final al test."""
    resultats, prob_test, prob_oof, ajustats = [], {}, {}, {}
    for nom, (model, grid) in models.items():
        if grid:
            cerca = GridSearchCV(model, grid, scoring="average_precision", cv=CV, n_jobs=-1)
            cerca.fit(X_train, y_train, groups=groups)
            model = cerca.best_estimator_
            params = {k.replace("clf__", ""): v for k, v in cerca.best_params_.items()}
        else:
            params = {}

        p_oof = cross_val_predict(clone(model), X_train, y_train, cv=CV, groups=groups,
                                  method="predict_proba")[:, 1]
        model.fit(X_train, y_train)
        p_test = model.predict_proba(X_test)[:, 1]
        prob_test[nom], prob_oof[nom], ajustats[nom] = p_test, p_oof, model

        if nom == NOM_DUMMY:
            llindars = {"0,5": 0.5}
        else:
            llindars = {"Youden": llindar_youden(y_train, p_oof),
                        f"Recall >= {RECALL_MINIM:.0%}": llindar_recall_minim(y_train, p_oof)}
        for criteri, llindar in llindars.items():
            for conjunt, y, p in [("CV train", y_train, p_oof), ("Test", y_test, p_test)]:
                resultats.append({"Model": nom, "Conjunt": conjunt, "Criteri llindar": criteri,
                                  "Llindar": llindar, **metriques(y, p, llindar), "Hiperparàmetres": params})
        if verbose:
            print(f"{nom:30s} CV PR-AUC={average_precision_score(y_train, p_oof):.3f}  "
                  f"Test PR-AUC={average_precision_score(y_test, p_test):.3f}  {params}")
    return pd.DataFrame(resultats), prob_test, prob_oof, ajustats


def bootstrap_aparellat(y, probs, parelles, n=1000, seed=RANDOM_STATE):
    """Bootstrap APARELLAT de la diferència de PR-AUC entre parelles de models.

    A cada rèplica es remostregen els mateixos incendis per a tots els models, així la
    variabilitat de la mostra afecta igual als dos models i només queda la diferència real.
    Si l'interval del 95 % de la diferència no inclou el 0, la diferència és significativa.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    difs = {par: [] for par in parelles}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            continue
        ap = {m: average_precision_score(y[idx], probs[m][idx]) for m in {m for par in parelles for m in par}}
        for a, b in parelles:
            difs[(a, b)].append(ap[a] - ap[b])
    files = []
    for (a, b), d in difs.items():
        d = np.array(d)
        files.append({"Model A": a, "Model B": b,
                      "PR-AUC A": average_precision_score(y, probs[a]),
                      "PR-AUC B": average_precision_score(y, probs[b]),
                      "Diferència (A - B)": average_precision_score(y, probs[a]) - average_precision_score(y, probs[b]),
                      "IC95 inf": np.percentile(d, 2.5), "IC95 sup": np.percentile(d, 97.5),
                      "% rèpliques A > B": (d > 0).mean()})
    return pd.DataFrame(files)
