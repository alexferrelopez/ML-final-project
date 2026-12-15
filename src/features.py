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
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder

from config import MODELS, RANDOM_STATE

TARGET = "incendi_gran"

# Blocs base (v1/v2)
METEO = ["temp_max", "hr_min", "vent_mitja", "ratxa_max", "precipitacio",
         "pluja_7d", "pluja_30d", "pluja_90d", "dies_sense_pluja", "balanc_hidric_30d"]
METEO_NET = ["temp_max", "hr_min", "vent_mitja", "ratxa_max", "precipitacio",
             "pluja_30d", "pluja_90d", "balanc_hidric_30d"]
FWI = ["ffmc", "dmc", "dc", "isi", "fwi"]
CALENDARI = ["dia_any_sin", "dia_any_cos", "cap_de_setmana"]
ACTIVITAT = ["incendis_comarca_7d"]
ACTIVITAT_CAT = ["incendis_cat_3d", "incendis_cat_7d"]
MUNICIPI = ["altitud_municipi", "log_densitat", "lat", "lon"]

def est(cols):
    """Mateixes variables, però de l'estació XEMA més propera al municipi."""
    return [f"{c}_est" for c in cols]


# Nous blocs seleccionats per ablació a la CV (v3):
METEO_DEPURAT_EST = [
    "temp_max_est", "hr_min_est", "vent_mitja_est", "ratxa_max_est",
    "precipitacio_est", "pluja_90d_est",
] + est(FWI)
METEO_EXTRA_EST = [
    "vent_nord_est", "vent_oest_est",
    "temp_min_est", "hr_max_est", "amplitud_termica_est",
    "radiacio_solar_est",
]
BOMBERS = ["dist_bombers_km", "n_bombers_20km"]
EGIF_PRIORS = ["egif_temps_resposta_med", "egif_pct_112", "egif_pct_bosc_arbrat"]
# Variables conegudes en el moment exacte de l'avís (EGIF fila a fila, zero leakage):
AVIS_EGIF = [
    "hora_det", "hora_sin", "hora_cos", "hores_fins_posta",
    "detectat_vigilancia", "detectat_patrulla", "detectat_112",
    "dist_nucli_urba_km", "dist_bombers_incendi_km", "n_bombers_20km_incendi",
    "lat_incendi", "lon_incendi",
]
MUNICIPI_SENSE_COORDS = ["altitud_municipi", "log_densitat"]


# Conjunts candidats (variables numèriques). Cada un es prova amb i sense la comarca.
CONJUNTS = {
    "A. Meteo comarcal (v1)": METEO + CALENDARI + ACTIVITAT,
    "E. Estació + FWI + municipi (v2)": est(METEO + FWI) + ["dist_estacio_km"] + CALENDARI + ACTIVITAT + MUNICIPI,
    "F. v3 depurat (radiació, vent dir., Tmin/HRmax)": (
        METEO_DEPURAT_EST + METEO_EXTRA_EST + CALENDARI + MUNICIPI
    ),
    "G. F + parcs de Bombers": (
        METEO_DEPURAT_EST + METEO_EXTRA_EST + CALENDARI + MUNICIPI + BOMBERS
    ),
    "I. v4: F + avís EGIF (hora, coord., detector, Bombers)": (
        METEO_DEPURAT_EST + METEO_EXTRA_EST + CALENDARI + MUNICIPI_SENSE_COORDS + AVIS_EGIF
    ),
    "J. v4: I + priors històrics EGIF (1995-2010)": (
        METEO_DEPURAT_EST + METEO_EXTRA_EST + CALENDARI + MUNICIPI_SENSE_COORDS + AVIS_EGIF + EGIF_PRIORS
    ),
}

NOMS_LLEGIBLES = {
    "temp_max": "Temperatura màxima",
    "temp_min": "Temperatura mínima",
    "hr_min": "Humitat mínima",
    "hr_max": "Humitat màxima",
    "hr_mitjana": "Humitat mitjana",
    "radiacio_solar": "Radiació solar global",
    "vent_mitja": "Vent mitjà (10 m)",
    "ratxa_max": "Ratxa màxima de vent (10 m)",
    "vent_nord": "Vent component Nord (Tramuntana)",
    "vent_oest": "Vent component Oest (Ponent)",
    "precipitacio": "Pluja del dia",
    "pluja_7d": "Pluja 7 dies abans",
    "pluja_30d": "Pluja 30 dies abans",
    "pluja_90d": "Pluja 90 dies abans",
    "dies_sense_pluja": "Dies seguits sense pluja",
    "dies_calor_7d": "Dies >= 30 °C (7 dies abans)",
    "dies_secs_7d": "Dies HR <= 30 % (7 dies abans)",
    "tmax_7d": "Tmax mitjana 7 dies abans",
    "hrmin_7d": "Humitat mínima 7 dies abans",
    "balanc_hidric_30d": "Balanç hídric 30 dies",
    "vpd": "Dèficit de pressió de vapor (VPD)",
    "amplitud_termica": "Amplitud tèrmica diària",
    "ratio_ratxa": "Ràtio ratxa / vent mitjà",
    "temp_max_anom": "Anomalia de Tmax vs mes",
    "hr_min_anom": "Anomalia d'HR min vs mes",
    "fwi_anom": "Anomalia de FWI vs mes",
    "log_fwi": "FWI (log)",
    "log_isi": "ISI (log)",
    "ffmc": "FWI: humitat combustible fi (FFMC)",
    "dmc": "FWI: humitat de l'humus (DMC)",
    "dc": "FWI: sequera profunda (DC)",
    "isi": "FWI: propagació inicial (ISI)",
    "bui": "FWI: combustible disponible (BUI)",
    "fwi": "FWI: índex final",
    "incendis_comarca_7d": "Incendis a la comarca (7 dies)",
    "incendis_cat_3d": "Incendis a Catalunya (3 dies)",
    "incendis_cat_7d": "Incendis a Catalunya (7 dies)",
    "dia_any_sin": "Època de l'any (sin)",
    "dia_any_cos": "Època de l'any (cos)",
    "cap_de_setmana": "Cap de setmana",
    "altitud_municipi": "Altitud del municipi",
    "log_densitat": "Densitat de població (log)",
    "log_superficie": "Superfície del municipi (log)",
    "es_muntanya": "Municipi de muntanya",
    "es_costa": "Municipi costaner",
    "dist_bombers_km": "Distància al Parc de Bombers (km)",
    "n_bombers_20km": "Parcs de Bombers a < 20 km",
    "egif_temps_resposta_med": "Temps de resposta històric (min, EGIF)",
    "egif_pct_112": "% avisos 112 històrics (EGIF)",
    "egif_pct_bosc_arbrat": "% incendis en bosc arbrat (EGIF)",
    "egif_pct_espai_protegit": "% incendis en espai protegit (EGIF)",
    "egif_log_incendis_hist": "Activitat històrica d'incendis (log, EGIF)",
    "lat": "Latitud",
    "lon": "Longitud",
    "lat_incendi": "Latitud exacta d'ignició",
    "lon_incendi": "Longitud exacta d'ignició",
    "hora_det": "Hora de detecció",
    "hora_sin": "Hora de detecció (sin)",
    "hora_cos": "Hora de detecció (cos)",
    "hores_fins_posta": "Hores de llum fins a la posta de sol",
    "detectat_vigilancia": "Detectat per punt de vigilància",
    "detectat_patrulla": "Detectat per patrulla / agents / bombers",
    "detectat_112": "Primer avís pel 112",
    "dist_nucli_urba_km": "Distància ignició al nucli urbà (km)",
    "dist_bombers_incendi_km": "Distància ignició al Parc de Bombers (km)",
    "n_bombers_20km_incendi": "Parcs de Bombers a < 20 km de la ignició",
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


def make_preprocessor(numeriques, categoriques, scale=True, impute=True, cat_encoding="onehot"):
    """Imputació, escalat i codificació dins del pipeline: s'ajusten només amb les dades
    d'entrenament de cada fold, així no es filtra informació de validació ni de test."""
    num_steps = []
    if impute:
        num_steps.append(("imputer", SimpleImputer(strategy="median")))
    if scale:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps) if num_steps else "passthrough"
    transformadors = [("num", num_pipe, numeriques)]
    if categoriques:
        if cat_encoding == "target":
            cat_pipe = Pipeline([
                ("te", TargetEncoder(smooth="auto", cv=5, random_state=RANDOM_STATE)),
                *([("scaler", StandardScaler())] if scale else []),
            ])
            transformadors.append(("cat", cat_pipe, categoriques))
        else:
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
