# -*- coding: utf-8 -*-
"""Peces comunes de modelatge: definició dels models, mètriques, llindars i bootstrap.

Les fan servir 05_train_models.py (objectiu >= 1 ha) i 09_variant_10ha.py (objectiu >= 10 ha),
així les dues anàlisis són exactament el mateix procediment amb un objectiu diferent.

Validació creuada: Leave-One-Year-Out (LeaveOneGroupOut sobre els 11 anys de train 2011-2021),
sense leakage temporal ni d'episodis meteorològics.
"""

import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, VotingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import GridSearchCV, LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.tree import DecisionTreeClassifier

from config import RANDOM_STATE, RECALL_MINIM
from features import Regla30, make_preprocessor

warnings.filterwarnings("ignore", category=UserWarning)

# Validació creuada Leave-One-Year-Out (11 folds, un per any de 2011 a 2021):
# cada fold avalua una temporada sencera mai vista.
CV = LeaveOneGroupOut()

NOM_LR = "Regressió logística"
NOM_SPLINE_LR = "Regressió logística (Splines)"
NOM_ARBRE = "Arbre de decisió"
NOM_RF = "Random Forest"
NOM_ET = "Extra Trees"
NOM_GB = "Gradient Boosting"
NOM_LGBM = "LightGBM"
NOM_CAT = "CatBoost"
NOM_ENS = "Ensemble (LGBM+Cat+ET+RF)"
NOM_DUMMY = "Baseline: Dummy (proporció)"
NOM_REGLA = "Baseline: regla del 30"


def crea_models(numeriques, categoriques):
    """Els 2 baselines i els models principals, cadascun amb la seva graella d'hiperparàmetres."""
    sufix = "_est" if "temp_max_est" in numeriques else ""

    def pre(scale, impute=True):
        return make_preprocessor(numeriques, categoriques, scale=scale, impute=impute)

    return {
        NOM_DUMMY: (DummyClassifier(strategy="prior"), None),
        NOM_REGLA: (Regla30(sufix=sufix), None),
        NOM_LR: (
            Pipeline([("pre", pre(True)),
                      ("clf", LogisticRegression(class_weight="balanced", max_iter=5000))]),
            {"clf__C": [0.01, 0.1, 1, 10]},
        ),
        NOM_SPLINE_LR: (
            Pipeline([("pre", pre(True)),
                      ("spl", SplineTransformer(n_knots=4, degree=2, include_bias=False)),
                      ("clf", LogisticRegression(max_iter=5000))]),
            {"clf__C": [0.005, 0.02, 0.1]},
        ),
        NOM_ARBRE: (
            Pipeline([("pre", pre(False)),
                      ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE))]),
            {"clf__max_depth": [3, 4, 5, 6], "clf__min_samples_leaf": [30, 60, 100]},
        ),
        NOM_RF: (
            Pipeline([("pre", pre(False)),
                      ("clf", RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__min_samples_leaf": [8, 15], "clf__max_features": ["sqrt", 0.4]},
        ),
        NOM_ET: (
            Pipeline([("pre", pre(False)),
                      ("clf", ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=RANDOM_STATE))]),
            {"clf__min_samples_leaf": [8, 12, 16], "clf__max_features": ["sqrt", 0.5]},
        ),
        NOM_GB: (
            Pipeline([("pre", pre(False, impute=False)),
                      ("clf", HistGradientBoostingClassifier(max_iter=300, min_samples_leaf=30,
                                                             random_state=RANDOM_STATE))]),
            {"clf__learning_rate": [0.02, 0.04], "clf__max_depth": [2, 3, 4],
             "clf__l2_regularization": [1.0, 5.0]},
        ),
        NOM_LGBM: (
            Pipeline([("pre", pre(False, impute=False)),
                      ("clf", lgb.LGBMClassifier(n_estimators=300, subsample=0.8, subsample_freq=1,
                                                 colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0,
                                                 random_state=RANDOM_STATE, verbose=-1, n_jobs=-1))]),
            {"clf__learning_rate": [0.02, 0.03], "clf__num_leaves": [7, 15],
             "clf__min_child_samples": [30, 50]},
        ),
        NOM_CAT: (
            Pipeline([("pre", pre(False, impute=False)),
                      ("clf", CatBoostClassifier(iterations=400, random_seed=RANDOM_STATE,
                                                 allow_writing_files=False, verbose=0, thread_count=-1))]),
            {"clf__learning_rate": [0.02, 0.04], "clf__depth": [4, 5], "clf__l2_leaf_reg": [5.0, 10.0]},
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


def _avalua_i_desa(nom, model, params, p_oof, p_test, y_train, y_test,
                   resultats, prob_test, prob_oof, ajustats, verbose=True):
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
        print(f"{nom:32s} CV PR-AUC={average_precision_score(y_train, p_oof):.3f}  "
              f"CV ROC={roc_auc_score(y_train, p_oof):.3f}  "
              f"Test PR-AUC={average_precision_score(y_test, p_test):.3f}  "
              f"Test ROC={roc_auc_score(y_test, p_test):.3f}  {params}")


def ajusta_i_avalua(models, X_train, y_train, groups, X_test, y_test, verbose=True, amb_ensemble=True):
    """Per a cada model: cerca d'hiperparàmetres (LOYO per anys, PR-AUC), prediccions OOF del
    train per triar els llindars, ensemble soft dels 4 models d'arbres diversos, i avaluació final."""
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
                                  method="predict_proba", n_jobs=-1)[:, 1]
        model.fit(X_train, y_train)
        p_test = model.predict_proba(X_test)[:, 1]
        _avalua_i_desa(nom, model, params, p_oof, p_test, y_train, y_test,
                       resultats, prob_test, prob_oof, ajustats, verbose=verbose)

    # Ensemble soft dels 4 models d'arbres diversos (LGBM + CatBoost + Extra Trees + Random Forest)
    membres = [(k, ajustats[k]) for k in [NOM_LGBM, NOM_CAT, NOM_ET, NOM_RF] if k in ajustats]
    if amb_ensemble and len(membres) == 4:
        ens = VotingClassifier(
            estimators=[(f"m{i}", clone(m)) for i, (_, m) in enumerate(membres)],
            voting="soft",
        )
        # Les prediccions OOF de l'ensemble són exactament la mitjana de les OOF dels seus membres
        p_oof_ens = np.mean([prob_oof[k] for k, _ in membres], axis=0)
        ens.fit(X_train, y_train)
        p_test_ens = ens.predict_proba(X_test)[:, 1]
        _avalua_i_desa(NOM_ENS, ens, {"membres": [k for k, _ in membres]},
                       p_oof_ens, p_test_ens, y_train, y_test,
                       resultats, prob_test, prob_oof, ajustats, verbose=verbose)

    return pd.DataFrame(resultats), prob_test, prob_oof, ajustats


def bootstrap_aparellat(y, probs, parelles, n=1000, seed=RANDOM_STATE):
    """Bootstrap APARELLAT de la diferència de PR-AUC entre parelles de models."""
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
