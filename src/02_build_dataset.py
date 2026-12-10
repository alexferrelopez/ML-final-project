# -*- coding: utf-8 -*-
"""Pas 2: construcció del dataset (una fila per incendi).

Per a cada incendi afegim tres blocs d'informació:

  A. Meteorologia de la COMARCA (mitjana de totes les seves estacions) el dia de l'inici:
     - Meteo del dia: temperatura màxima, humitat mínima, vent, ratxa màxima, pluja.
     - Meteo dels dies anteriors (finestres que acaben el dia ABANS de l'incendi):
       pluja acumulada de 7/30/90 dies, dies sense pluja, mitjanes de 7 dies i
       balanç hídric de 30 dies (pluja - evapotranspiració).
     - Índex de risc FWI canadenc (vegeu fwi.py), calculat amb la meteo comarcal.
  B. Les mateixes variables, però de l'ESTACIÓ XEMA MÉS PROPERA al municipi de l'incendi
     (columnes acabades en "_est"). La mitjana comarcal dilueix el vent i la humitat locals;
     l'estació propera hauria de representar millor les condicions on comença el foc.
  C. Variables fixes del MUNICIPI: altitud, densitat de població (proxy de la interfície
     urbana-forestal) i coordenades.
  + Calendari (mes, dia de l'any en forma cíclica, cap de setmana) i activitat recent
    (incendis a la mateixa comarca els 7 dies anteriors).

Si una comarca no té dades un dia (o no té cap estació, com el Moianès), fem servir la mitjana
de la seva província aquell dia. Si cap estació a menys de DIST_MAX_ESTACIO_KM té dades reals
aquell dia, les variables "_est" agafen el valor de la comarca.

IMPORTANT (data leakage): les hectàrees cremades només es coneixen quan l'incendi
s'ha apagat. Es guarden al CSV per a l'anàlisi, però MAI s'han de fer servir com a variable
d'entrada. Les variables d'entrada candidates són a features.py.
"""

import numpy as np
import pandas as pd

from config import DATA_PROCESSED, DATA_RAW, DIST_MAX_ESTACIO_KM, LLINDAR_HA, XEMA_VARIABLES
from fwi import calcular_fwi

# El Lluçanès és comarca des del 2023; abans els seus municipis eren d'Osona.
# Com que els incendis 2011-2024 fan servir majoritàriament el codi antic, comptem
# la seva estació com a Osona.
REMAP_COMARCA_ESTACIO = {43: 24}

# Codis de província INE (2 primers dígits del codi de municipi)
PROVINCIES = {8: "Barcelona", 17: "Girona", 25: "Lleida", 43: "Tarragona"}

METEO_COLS = ["temp_mitjana", "temp_max", "hr_mitjana", "hr_min", "precipitacio",
              "vent_mitja", "ratxa_max", "et0"]
FWI_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]
# Variables que també calculem a nivell d'estació (sufix "_est")
VARS_ESTACIO = ["temp_max", "hr_min", "vent_mitja", "ratxa_max", "precipitacio",
                "pluja_7d", "pluja_30d", "pluja_90d", "dies_sense_pluja", "balanc_hidric_30d"] + FWI_COLS


def load_estacions():
    est = pd.read_csv(DATA_RAW / "estacions_xema.csv", dtype=str)
    est = est[["CODI_ESTACIO", "CODI_COMARCA", "CODI_PROVINCIA", "LATITUD", "LONGITUD", "ALTITUD"]].copy()
    est.columns = ["codi_estacio", "codi_comarca", "codi_provincia", "lat", "lon", "altitud"]
    est["codi_comarca"] = est["codi_comarca"].astype(int).replace(REMAP_COMARCA_ESTACIO)
    est["codi_provincia"] = est["codi_provincia"].astype(int)
    for c in ["lat", "lon", "altitud"]:
        est[c] = pd.to_numeric(est[c], errors="coerce")
    return est


def load_municipis():
    """Coordenades del cap de municipi + altitud, superfície i població (Idescat / Generalitat)."""
    caps = pd.read_csv(DATA_RAW / "municipis_coordenades.csv", dtype=str)
    caps = caps[["Codi municipi", "Municipi", "Codi comarca", "Comarca", "Latitud", "Longitud"]].copy()
    caps.columns = ["codi_municipi", "municipi", "codi_comarca", "comarca", "lat", "lon"]
    caps["codi_comarca"] = caps["codi_comarca"].astype(int).replace(REMAP_COMARCA_ESTACIO)
    ens = pd.read_csv(DATA_RAW / "ens_locals.csv", dtype=str)
    ens = ens[ens["TIPUS_ENS"] == "Municipis"][["CODI_6", "ALÇADA", "SUPERFICIE", "POBLACIO"]].copy()
    ens.columns = ["codi_municipi", "altitud_municipi", "superficie_km2", "poblacio"]
    mun = caps.merge(ens, on="codi_municipi", how="left")
    mun["codi_municipi"] = mun["codi_municipi"].astype(int)
    for c in ["lat", "lon", "altitud_municipi", "superficie_km2", "poblacio"]:
        mun[c] = pd.to_numeric(mun[c], errors="coerce")
    # Població del darrer any publicat: és una variable estructural (canvia poc en 14 anys)
    mun["densitat_poblacio"] = mun["poblacio"] / mun["superficie_km2"]
    return mun


def load_meteo_estacio_dia():
    """Taula ampla: una fila per (estació, dia) i una columna per variable."""
    parts = []
    for codi, nom in XEMA_VARIABLES.items():
        df = pd.read_parquet(DATA_RAW / f"xema_{codi}_{nom}.parquet")
        df["variable"] = nom
        parts.append(df)
    llarg = pd.concat(parts, ignore_index=True)
    ample = llarg.pivot_table(index=["codi_estacio", "data_lectura"], columns="variable",
                              values="valor", aggfunc="mean").reset_index()
    ample = ample.rename(columns={"data_lectura": "data"})
    ample.columns.name = None

    # Unes estacions mesuren el vent a 10 m i altres a 2 m: fem servir el que hi hagi
    ample["vent_mitja"] = ample["vent_mitja_10m"].fillna(ample["vent_mitja_2m"])
    ample["ratxa_max"] = ample["ratxa_max_10m"].fillna(ample["ratxa_max_2m"])
    return ample.drop(columns=["vent_mitja_10m", "vent_mitja_2m", "ratxa_max_10m", "ratxa_max_2m"])


def meteo_per_comarca(meteo_est, est):
    m = meteo_est.merge(est[["codi_estacio", "codi_comarca", "codi_provincia"]], on="codi_estacio", how="inner")
    per_comarca = m.groupby(["codi_comarca", "data"])[METEO_COLS].mean()
    per_provincia = m.groupby(["codi_provincia", "data"])[METEO_COLS].mean()

    comarca_prov = est.groupby("codi_comarca")["codi_provincia"].agg(lambda s: s.mode()[0])
    comarca_prov.loc[42] = 8  # Moianès (sense estació): província de Barcelona

    dies = pd.date_range(meteo_est["data"].min(), meteo_est["data"].max(), freq="D")
    graella = pd.MultiIndex.from_product([sorted(comarca_prov.index), dies],
                                         names=["codi_comarca", "data"]).to_frame(index=False)
    graella["codi_provincia"] = graella["codi_comarca"].map(comarca_prov)

    out = graella.merge(per_comarca.reset_index(), on=["codi_comarca", "data"], how="left")
    prov = graella[["codi_provincia", "data"]].merge(per_provincia.reset_index(),
                                                      on=["codi_provincia", "data"], how="left")
    out["meteo_de_provincia"] = out["temp_max"].isna() & prov["temp_max"].notna()
    for c in METEO_COLS:
        out[c] = out[c].fillna(prov[c])
    return out


def meteo_estacio_completa(meteo_est, est, meteo_com):
    """Sèrie diària completa de cada estació. Els dies sense dada de l'estació s'omplen amb la
    mitjana de la seva comarca, perquè les finestres de pluja i el FWI (que té memòria) no es
    trenquin. La columna dada_real indica si l'estació va mesurar realment aquell dia."""
    dies = pd.date_range(meteo_est["data"].min(), meteo_est["data"].max(), freq="D")
    graella = pd.MultiIndex.from_product([sorted(est["codi_estacio"]), dies],
                                         names=["codi_estacio", "data"]).to_frame(index=False)
    graella = graella.merge(est[["codi_estacio", "codi_comarca"]], on="codi_estacio", how="left")
    out = graella.merge(meteo_est[["codi_estacio", "data"] + METEO_COLS], on=["codi_estacio", "data"], how="left")
    out["dada_real"] = out["temp_max"].notna() & out["hr_min"].notna()
    com = graella[["codi_comarca", "data"]].merge(meteo_com[["codi_comarca", "data"] + METEO_COLS],
                                                  on=["codi_comarca", "data"], how="left")
    for c in METEO_COLS:
        out[c] = out[c].fillna(com[c])
    return out


def afegir_finestres(meteo, clau):
    """Variables dels dies anteriors. Fem shift(1) perquè la finestra acabi el dia abans."""
    meteo = meteo.sort_values([clau, "data"]).reset_index(drop=True)
    g = meteo.groupby(clau, group_keys=False)

    def rolling_sum(col, n):
        return g[col].transform(lambda s: s.shift(1).rolling(n, min_periods=int(n * 0.7)).sum())

    def rolling_mean(col, n):
        return g[col].transform(lambda s: s.shift(1).rolling(n, min_periods=int(n * 0.7)).mean())

    meteo["pluja_7d"] = rolling_sum("precipitacio", 7)
    meteo["pluja_30d"] = rolling_sum("precipitacio", 30)
    meteo["pluja_90d"] = rolling_sum("precipitacio", 90)
    meteo["tmax_7d"] = rolling_mean("temp_max", 7)
    meteo["hrmin_7d"] = rolling_mean("hr_min", 7)
    meteo["balanc_hidric_30d"] = meteo["pluja_30d"] - rolling_sum("et0", 30)

    def dies_sense_pluja(s):
        plou = (s.shift(1) >= 1.0)
        grups = plou.cumsum()
        comptador = (~plou).groupby(grups).cumsum()
        return comptador.where(grups > 0)

    meteo["dies_sense_pluja"] = g["precipitacio"].transform(dies_sense_pluja)
    return meteo


def afegir_fwi(meteo, clau):
    """Calcula el FWI de cada sèrie (comarca o estació). Les poques dades que encara falten
    s'omplen amb el valor del dia anterior (la pluja, amb 0) perquè l'índex no s'interrompi."""
    meteo = meteo.sort_values([clau, "data"]).reset_index(drop=True)
    entrades = {c: meteo.pivot(index="data", columns=clau, values=c).ffill().bfill()
                for c in ["temp_max", "hr_min", "vent_mitja"]}
    entrades["precipitacio"] = meteo.pivot(index="data", columns=clau, values="precipitacio").fillna(0)
    # Les estacions sense cap dada de vent en tot el període: vent típic (mediana global)
    entrades["vent_mitja"] = entrades["vent_mitja"].fillna(float(np.nanmedian(entrades["vent_mitja"])))
    dies = entrades["temp_max"].index
    codis = calcular_fwi(entrades["temp_max"].to_numpy(), entrades["hr_min"].to_numpy(),
                         entrades["vent_mitja"].to_numpy() * 3.6,  # m/s -> km/h
                         entrades["precipitacio"].to_numpy(), dies.month.to_numpy())
    columnes = entrades["temp_max"].columns
    llarg = pd.concat({k: pd.DataFrame(v, index=dies, columns=columnes).stack() for k, v in codis.items()},
                      axis=1).reset_index()
    llarg.columns = ["data", clau] + list(codis)
    return meteo.merge(llarg, on=["data", clau], how="left")


def load_incendis():
    f = pd.read_csv(DATA_RAW / "incendis_2011_2024.csv", dtype=str)
    f.columns = ["data", "codi_comarca", "comarca", "codi_municipi", "municipi",
                 "ha_arbrades", "ha_no_arbrades", "ha_no_forestal", "ha_forestal"]
    f["data"] = pd.to_datetime(f["data"], dayfirst=True)
    f["codi_comarca"] = f["codi_comarca"].astype(int)
    for c in ["ha_arbrades", "ha_no_arbrades", "ha_no_forestal", "ha_forestal"]:
        f[c] = pd.to_numeric(f[c].str.replace(",", "."), errors="coerce")
    f["codi_provincia"] = f["codi_municipi"].str.zfill(6).str[:2].astype(int)
    f["codi_municipi"] = f["codi_municipi"].astype(int)
    return f


def afegir_activitat_recent(f):
    """Incendis a la mateixa comarca els 7 dies anteriors (sense comptar el mateix dia)."""
    diari = f.groupby(["codi_comarca", "data"]).size().rename("n").reset_index()
    dies = pd.date_range(f["data"].min() - pd.Timedelta(days=7), f["data"].max(), freq="D")
    graella = pd.MultiIndex.from_product([diari["codi_comarca"].unique(), dies],
                                         names=["codi_comarca", "data"]).to_frame(index=False)
    graella = graella.merge(diari, on=["codi_comarca", "data"], how="left").fillna({"n": 0})
    graella = graella.sort_values(["codi_comarca", "data"])
    graella["incendis_comarca_7d"] = (graella.groupby("codi_comarca")["n"]
                                      .transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum()))
    return f.merge(graella[["codi_comarca", "data", "incendis_comarca_7d"]],
                   on=["codi_comarca", "data"], how="left")


def distancies_km(lat1, lon1, lat2, lon2):
    """Distància de cada punt 1 a cada punt 2 (fórmula de l'haversinus). Retorna una matriu."""
    lat1, lon1, lat2, lon2 = map(np.radians, (np.asarray(lat1)[:, None], np.asarray(lon1)[:, None],
                                              np.asarray(lat2)[None, :], np.asarray(lon2)[None, :]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def estacions_candidates(mun, est):
    """Per a cada municipi, les estacions a menys de DIST_MAX_ESTACIO_KM, ordenades per distància."""
    d = distancies_km(mun["lat"], mun["lon"], est["lat"], est["lon"])
    files = []
    for i, codi in enumerate(mun["codi_municipi"]):
        for j in np.argsort(d[i]):
            if d[i, j] > DIST_MAX_ESTACIO_KM:
                break
            files.append((codi, est["codi_estacio"].iloc[j], d[i, j]))
    return pd.DataFrame(files, columns=["codi_municipi", "codi_estacio", "dist_estacio_km"])


def afegir_estacio_propera(f, candidates, meteo_est):
    """Per a cada incendi, la meteo de l'estació més propera que va mesurar aquell dia."""
    cols = ["codi_estacio", "data", "dada_real"] + VARS_ESTACIO
    parelles = (f[["id_incendi", "codi_municipi", "data"]]
                .merge(candidates, on="codi_municipi", how="inner")
                .merge(meteo_est[cols], on=["codi_estacio", "data"], how="inner"))
    parelles = parelles[parelles["dada_real"]].sort_values(["id_incendi", "dist_estacio_km"])
    millor = parelles.drop_duplicates("id_incendi")
    millor = millor.rename(columns={c: f"{c}_est" for c in VARS_ESTACIO})
    f = f.merge(millor[["id_incendi", "codi_estacio", "dist_estacio_km"] + [f"{c}_est" for c in VARS_ESTACIO]],
                on="id_incendi", how="left")
    f["meteo_estacio_propera"] = f["codi_estacio"].notna()
    # Sense estació propera amb dades: valor de la comarca (i distància = límit màxim)
    for c in VARS_ESTACIO:
        f[f"{c}_est"] = f[f"{c}_est"].fillna(f[c])
    f["dist_estacio_km"] = f["dist_estacio_km"].fillna(DIST_MAX_ESTACIO_KM)
    return f


def main():
    est = load_estacions()
    mun = load_municipis()
    print("Carregant meteo per estació...")
    meteo_est = load_meteo_estacio_dia()
    print(f"  {len(meteo_est):,} files (estació, dia)")

    meteo = meteo_per_comarca(meteo_est, est)
    meteo = afegir_finestres(meteo, "codi_comarca")
    meteo = afegir_fwi(meteo, "codi_comarca")
    meteo.to_parquet(DATA_PROCESSED / "meteo_comarca_dia.parquet", index=False)
    print(f"Meteo per comarca i dia: {len(meteo):,} files")

    print("Sèries completes per estació (finestres i FWI)...")
    meteo_e = meteo_estacio_completa(meteo_est, est, meteo)
    meteo_e = afegir_finestres(meteo_e, "codi_estacio")
    meteo_e = afegir_fwi(meteo_e, "codi_estacio")
    meteo_e[["codi_estacio", "data", "dada_real"] + VARS_ESTACIO].astype(
        {c: "float32" for c in VARS_ESTACIO}).to_parquet(DATA_PROCESSED / "meteo_estacio_dia.parquet", index=False)
    print(f"Meteo per estació i dia: {len(meteo_e):,} files ({meteo_e['dada_real'].mean():.0%} amb dada real)")

    f = load_incendis()
    n0 = len(f)
    f = f.dropna(subset=["ha_forestal"]).reset_index(drop=True)
    print(f"Incendis: {n0} files, {n0 - len(f)} eliminades per no tenir hectàrees (no es pot saber l'objectiu)")
    f["id_incendi"] = np.arange(len(f))

    f = afegir_activitat_recent(f)
    df = f.merge(meteo.drop(columns=["codi_provincia"]), on=["codi_comarca", "data"], how="left")

    candidates = estacions_candidates(mun, est)
    df = afegir_estacio_propera(df, candidates, meteo_e)
    df = df.merge(mun[["codi_municipi", "lat", "lon", "altitud_municipi", "densitat_poblacio"]],
                  on="codi_municipi", how="left")
    # La densitat va de 1 a 20.000 hab/km2: en escala logarítmica és molt més útil per a un model lineal
    df["log_densitat"] = np.log10(df["densitat_poblacio"] + 1)

    df["any"] = df["data"].dt.year
    df["mes"] = df["data"].dt.month
    doy = df["data"].dt.dayofyear
    df["dia_any_sin"] = np.sin(2 * np.pi * doy / 365.25)
    df["dia_any_cos"] = np.cos(2 * np.pi * doy / 365.25)
    df["cap_de_setmana"] = (df["data"].dt.dayofweek >= 5).astype(int)
    df["provincia"] = df["codi_provincia"].map(PROVINCIES)

    df["incendi_gran"] = (df["ha_forestal"] >= LLINDAR_HA).astype(int)

    df = df.sort_values(["data", "id_incendi"]).reset_index(drop=True)
    df.to_csv(DATA_PROCESSED / "dataset_incendis.csv", index=False)

    # Taules auxiliars per a l'app (estació més propera de cada municipi)
    mun.to_csv(DATA_PROCESSED / "municipis.csv", index=False)
    candidates.to_csv(DATA_PROCESSED / "estacions_candidates.csv", index=False)

    print(f"Dataset final: {df.shape[0]} incendis x {df.shape[1]} columnes")
    print(f"Incendis grans (>= {LLINDAR_HA} ha): {df['incendi_gran'].sum()} ({df['incendi_gran'].mean():.1%})")
    print(f"Incendis amb meteo de la província (comarca sense dades aquell dia): {df['meteo_de_provincia'].mean():.1%}")
    print(f"Incendis amb estació XEMA a menys de {DIST_MAX_ESTACIO_KM} km amb dades: "
          f"{df['meteo_estacio_propera'].mean():.1%} "
          f"(distància mediana {df.loc[df['meteo_estacio_propera'], 'dist_estacio_km'].median():.1f} km)")
    print("Valors que falten per columna:")
    print(df.isna().sum()[lambda s: s > 0].to_string())


if __name__ == "__main__":
    main()
