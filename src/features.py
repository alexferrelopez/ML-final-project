# -*- coding: utf-8 -*-
"""Variables d'entrada i preprocessament comuns a tots els scripts i a l'app.

Totes les variables candidates són informació disponible en el moment de l'avís de l'incendi.
Les hectàrees, l'any i el municipi (com a categoria) NO hi són: les hectàrees són el resultat
(leakage), l'any no generalitza al futur i el municipi té massa categories amb pocs incendis.

Les variables s'organitzen en blocs i 04_seleccio_variables.py compara diversos conjunts
(amb validació creuada al train). El conjunt escollit es guarda a models/variables_escollides.json
i és el que fan servir la resta de scripts i l'app.
"""

import json

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import MODELS

TARGET = "incendi_gran"

# Selecció per correlació (vegeu 05_correlacions.png): tmax_7d (r=0.92 amb temp_max) i
# hr_mitjana (r=0.85 amb hr_min) són redundants, i hrmin_7d no aportava res. Amb elles la
# regressió logística els donava signes contradictoris (una setmana calorosa "reduïa" el risc).
METEO = ["temp_max", "hr_min", "vent_mitja", "ratxa_max", "precipitacio",
         "pluja_7d", "pluja_30d", "pluja_90d", "dies_sense_pluja", "balanc_hidric_30d"]
# Índex FWI canadenc (fwi.py). Només els codis "de base" i l'índex final: BUI és una combinació
# de DMC i DC, i ISI de FFMC i el vent, així que afegir-los tots repetiria la mateixa informació.
FWI = ["ffmc", "dmc", "dc", "isi", "fwi"]
CALENDARI = ["dia_any_sin", "dia_any_cos", "cap_de_setmana"]
ACTIVITAT = ["incendis_comarca_7d"]
# Variables físiques del municipi: alternativa a la comarca que no depèn de l'historial de registres
MUNICIPI = ["altitud_municipi", "log_densitat", "lat", "lon"]


def est(cols):
    """Mateixes variables, però de l'estació XEMA més propera al municipi."""
    return [f"{c}_est" for c in cols]


# Conjunts candidats (variables numèriques). Cada un es prova amb i sense la comarca.
CONJUNTS = {
    "A. Meteo comarcal (v1)": METEO + CALENDARI + ACTIVITAT,
    "B. Meteo + FWI comarcals": METEO + FWI + CALENDARI + ACTIVITAT,
    "C. Meteo + FWI estació propera": est(METEO + FWI) + ["dist_estacio_km"] + CALENDARI + ACTIVITAT,
    "D. B + variables del municipi": METEO + FWI + CALENDARI + ACTIVITAT + MUNICIPI,
    "E. C + variables del municipi": est(METEO + FWI) + ["dist_estacio_km"] + CALENDARI + ACTIVITAT + MUNICIPI,
}

NOMS_LLEGIBLES = {
    "temp_max": "Temperatura màxima",
    "hr_min": "Humitat mínima",
    "hr_mitjana": "Humitat mitjana",
    "vent_mitja": "Vent mitjà",
    "ratxa_max": "Ratxa màxima de vent",
    "precipitacio": "Pluja del dia",
    "pluja_7d": "Pluja 7 dies abans",
    "pluja_30d": "Pluja 30 dies abans",
    "pluja_90d": "Pluja 90 dies abans",
    "dies_sense_pluja": "Dies seguits sense pluja",
    "tmax_7d": "Tmax mitjana 7 dies abans",
    "hrmin_7d": "Humitat mínima 7 dies abans",
    "balanc_hidric_30d": "Balanç hídric 30 dies",
    "ffmc": "FWI: humitat combustible fi (FFMC)",
    "dmc": "FWI: humitat de l'humus (DMC)",
    "dc": "FWI: sequera profunda (DC)",
    "isi": "FWI: propagació inicial (ISI)",
    "bui": "FWI: combustible disponible (BUI)",
    "fwi": "FWI: índex final",
    "incendis_comarca_7d": "Incendis a la comarca (7 dies)",
    "dia_any_sin": "Època de l'any (sin)",
    "dia_any_cos": "Època de l'any (cos)",
    "cap_de_setmana": "Cap de setmana",
    "altitud_municipi": "Altitud del municipi",
    "log_densitat": "Densitat de població (log)",
    "lat": "Latitud",
    "lon": "Longitud",
    "dist_estacio_km": "Distància a l'estació (km)",
    "comarca": "Comarca",
}
NOMS_LLEGIBLES.update({f"{k}_est": f"{v} (estació)" for k, v in list(NOMS_LLEGIBLES.items())})


def nom(col):
    return NOMS_LLEGIBLES.get(col, col)


def variables_escollides():
    """Variables del conjunt escollit a 04_seleccio_variables.py."""
    v = json.loads((MODELS / "variables_escollides.json").read_text(encoding="utf-8"))
    v["features"] = v["numeriques"] + v["categoriques"]
    return v


def make_preprocessor(numeriques, categoriques, scale=True):
    """Imputació, escalat i one-hot dins del pipeline: s'ajusten només amb les dades
    d'entrenament de cada fold, així no es filtra informació de validació ni de test."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    transformadors = [("num", Pipeline(num_steps), numeriques)]
    if categoriques:
        # Comarques amb menys de 30 incendis al train s'agrupen en una categoria "altres"
        transformadors.append(("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=30,
                                                    sparse_output=False), categoriques))
    return ColumnTransformer(transformadors)


class Regla30(BaseEstimator, ClassifierMixin):
    """Baseline de coneixement expert: la "regla del 30" dels bombers.
    Puntua cada incendi amb el nombre de condicions que compleix (0-3):
    temperatura > 30 °C, humitat < 30 % i ratxa de vent > 30 km/h.
    No aprèn res de les dades (fit no fa res). sufix="_est" fa servir l'estació propera."""

    def __init__(self, sufix=""):
        self.sufix = sufix

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def _punts(self, X):
        t = X[f"temp_max{self.sufix}"].to_numpy() > 30
        h = X[f"hr_min{self.sufix}"].to_numpy() < 30
        v = X[f"ratxa_max{self.sufix}"].to_numpy() > 30 / 3.6
        return (t.astype(int) + h.astype(int) + v.astype(int)) / 3

    def predict_proba(self, X):
        p = self._punts(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self._punts(X) == 1).astype(int)
