# -*- coding: utf-8 -*-
"""Configuració compartida per tots els scripts del projecte."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
MODELS = ROOT / "models"

for _p in (DATA_RAW, DATA_PROCESSED, FIGURES, MODELS):
    _p.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

# Portal de Dades Obertes de la Generalitat (Socrata)
SOCRATA = "https://analisi.transparenciacatalunya.cat"
ID_INCENDIS = "bks7-dkfd"       # Incendis forestals a Catalunya 2011-2024
ID_XEMA_DIARIES = "7bvh-jvq2"   # Dades meteorològiques diàries de la XEMA
ID_ESTACIONS = "yqwd-vj5e"      # Metadades de les estacions (comarca i coordenades de cada estació)
ID_CAPS_MUNICIPI = "wpyq-we8x"  # Caps de municipi georeferenciats (latitud i longitud de cada municipi)
ID_ENS_LOCALS = "ehvx-5ty7"     # Situació geogràfica dels ens locals (altitud, superfície i població)
ID_EQUIPAMENTS = "8gmd-gz7i"    # Equipaments de Catalunya (per extreure els Parcs de Bombers)

# Variables diàries de la XEMA que fem servir
XEMA_VARIABLES = {
    "1000": "temp_mitjana",
    "1001": "temp_max",
    "1002": "temp_min",
    "1100": "hr_mitjana",
    "1101": "hr_max",
    "1102": "hr_min",
    "1300": "precipitacio",
    "1400": "radiacio_solar",
    "1503": "vent_mitja_10m",
    "1504": "vent_mitja_6m",
    "1505": "vent_mitja_2m",
    "1509": "dir_vent_10m",
    "1510": "dir_vent_6m",
    "1511": "dir_vent_2m",
    "1512": "ratxa_max_10m",
    "1513": "ratxa_max_6m",
    "1514": "ratxa_max_2m",
    "1700": "et0",
}
# Comencem uns mesos abans del primer incendi per poder calcular la pluja acumulada de 90 dies
XEMA_ANY_INICI = 2010
XEMA_ANY_FI = 2024

# Objectiu: un incendi és "gran" si crema >= 1 ha de superfície forestal.
# És el llindar oficial que separa "conat" (< 1 ha) d'"incendi" a l'estadística espanyola (EGIF).
LLINDAR_HA = 1.0
# Variant més exigent (09_variant_10ha.py): incendis que necessiten un gran desplegament
LLINDAR_HA_VARIANT = 10.0

# Separació temporal: entrenem amb el passat i avaluem amb els últims 3 anys disponibles a l'EGIF (2020-2022)
ANY_FI_TRAIN = 2019  # train: 2011-2019 (9 anys, LOYO CV), test: 2020-2022 (3 anys)

# Criteri operatiu per triar el llindar de decisió (sempre amb les prediccions de validació
# creuada del train): el llindar més alt que encara detecta com a mínim aquest recall.
# Prioritzem no perdre incendis grans, però sense la sobrecàrrega d'alertes del llindar de Youden.
RECALL_MINIM = 0.60

# Estació XEMA més propera: si no n'hi ha cap amb dades reals a menys d'aquesta distància,
# fem servir les dades de la comarca
DIST_MAX_ESTACIO_KM = 25
