# -*- coding: utf-8 -*-
"""Pas 2: construcció del dataset (una fila per incendi).

Per a cada incendi afegim blocs d'informació disponibles en el moment de l'avís (sense data leakage):

  A. Meteorologia de la COMARCA (mitjana de totes les seves estacions) el dia de l'inici,
     finestres dels dies anteriors (acabades el dia ABANS) i índex FWI.
  B. Meteorologia de l'ESTACIÓ XEMA MÉS PROPERA (sufix "_est"):
     - Normalització d'altura del vent (6 m i 2 m -> 10 m, llei potencial alpha=0.16).
     - Selecció d'estació penalitzant el desnivell (distància efectiva 3D) i ajust tèrmic
       per gradient altitudinal (-6.5 °C/km).
     - Selecció específica de l'estació amb VENT real més propera (evita caure a la mitjana
       comarcal quan l'estació més propera només mesura T/HR) i recàlcul d'ISI/FWI locals.
     - Components vectorials del vent (nord = Tramuntana, oest = Ponent/Mestral), radiació
       solar, temperatura mínima, humitat màxima, dèficit de pressió de vapor (VPD), amplitud
       tèrmica, ràtio de ratxa i dies seguits de calor/sequedat (7 dies anteriors).
     - Anomalies meteorològiques respecte de la climatologia mensual de l'estació (calculada
       ESTRICTAMENT amb anys <= ANY_FI_TRAIN per no filtrar informació del test).
  C. Variables estructurals del MUNICIPI:
     - Altitud, densitat de població, superfície, ubicació orogràfica (muntanya/costa) i coordenades.
     - Distància al Parc de Bombers més proper i nombre de parcs a menys de 20 km.
     - Perfil estructural històric del municipi procedent de l'EGIF (2000..ANY_FI_TRAIN,
       ESTRICTAMENT passat, amb suavitzat bayesià): temps de resposta històric, % avisos 112,
       % superfície arbrada (combustible), % espai protegit i freqüència històrica d'incendis.
  D. Calendari (dia de l'any cíclic, cap de setmana) i activitat recent (comarca i Catalunya,
     els 3 i 7 dies anteriors).

IMPORTANT (data leakage): les hectàrees cremades només es coneixen quan l'incendi s'ha apagat.
Es guarden al CSV per a l'anàlisi, però MAI s'han de fer servir com a variable d'entrada.
"""

import numpy as np
import pandas as pd

from config import (ANY_FI_TRAIN, DATA_PROCESSED, DATA_RAW, DIST_MAX_ESTACIO_KM,
                    LLINDAR_HA, XEMA_VARIABLES)
from fwi import bui, calcular_fwi, fwi, isi

# El Lluçanès és comarca des del 2023; abans els seus municipis eren d'Osona.
REMAP_COMARCA_ESTACIO = {43: 24}

# Codis de província INE (2 primers dígits del codi de municipi)
PROVINCIES = {8: "Barcelona", 17: "Girona", 25: "Lleida", 43: "Tarragona"}

# Factors de conversió del vent a 10 m (perfil potencial en terreny rural, alpha = 0.16)
WIND_SCALE_6M = (10.0 / 6.0) ** 0.16   # ~1.085
WIND_SCALE_2M = (10.0 / 2.0) ** 0.16   # ~1.294
LAPSE_RATE_C_PER_M = 0.0065            # Gradient tèrmic vertical estàndard (-6.5 °C / km)

METEO_COLS = ["temp_mitjana", "temp_max", "temp_min", "hr_mitjana", "hr_max", "hr_min",
              "precipitacio", "radiacio_solar", "vent_mitja", "ratxa_max",
              "vent_nord", "vent_oest", "et0"]
FWI_COLS = ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]
WIND_VARS = ["vent_mitja", "ratxa_max", "vent_nord", "vent_oest"]
VARS_ESTACIO = ["temp_max", "temp_min", "hr_min", "hr_max", "radiacio_solar",
                "vent_mitja", "ratxa_max", "vent_nord", "vent_oest", "precipitacio",
                "pluja_7d", "pluja_30d", "pluja_90d", "dies_sense_pluja",
                "balanc_hidric_30d", "dies_calor_7d", "dies_secs_7d"] + FWI_COLS


def distancies_km(lat1, lon1, lat2, lon2):
    """Distància de cada punt 1 a cada punt 2 (fórmula de l'haversinus). Retorna una matriu."""
    lat1, lon1, lat2, lon2 = map(np.radians, (np.asarray(lat1, dtype=float)[:, None],
                                              np.asarray(lon1, dtype=float)[:, None],
                                              np.asarray(lat2, dtype=float)[None, :],
                                              np.asarray(lon2, dtype=float)[None, :]))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def load_estacions():
    est = pd.read_csv(DATA_RAW / "estacions_xema.csv", dtype=str)
    est = est[["CODI_ESTACIO", "CODI_COMARCA", "CODI_PROVINCIA", "LATITUD", "LONGITUD", "ALTITUD"]].copy()
    est.columns = ["codi_estacio", "codi_comarca", "codi_provincia", "lat", "lon", "altitud"]
    est["codi_comarca"] = est["codi_comarca"].astype(int).replace(REMAP_COMARCA_ESTACIO)
    est["codi_provincia"] = est["codi_provincia"].astype(int)
    for c in ["lat", "lon", "altitud"]:
        est[c] = pd.to_numeric(est[c], errors="coerce")
    return est


def load_egif_priors(mun_codi5_to_6):
    """Calcula perfils estructurals per municipi a partir de l'EGIF (1995..2010).

    ESTRICTAMENT sense data leakage ni al test ni dins dels folds de CV (2011-2021): només
    fa servir incendis ANTERIORS a 2011 i aplica suavitzat bayesià (m=10) cap a la
    mediana/mitjana global perquè els municipis amb pocs incendis no sobreajustin.
    """
    path = DATA_RAW / "egif_pif_1968_2023.csv.gz"
    if not path.exists():
        print("Avís: no s'ha trobat egif_pif_1968_2023.csv.gz, s'ometen els priors estructurals EGIF.")
        return pd.DataFrame(columns=["codi_municipi"])

    cols = ["anio", "idprovincia", "idmunicipio", "deteccion", "llegadapmt",
            "primeranotificaciondesde112", "superficiearboladatotal", "afectoespacionnatprot"]
    egif = pd.read_csv(path, sep=";", usecols=cols, dtype=str, low_memory=False)
    egif = egif[egif["idprovincia"].isin(["8", "17", "25", "43"])].copy()
    egif["anio"] = pd.to_numeric(egif["anio"], errors="coerce")
    egif = egif[(egif["anio"] >= 1995) & (egif["anio"] <= 2010)].copy()

    codi5 = egif["idprovincia"].str.zfill(2) + egif["idmunicipio"].str.zfill(3)
    egif["codi_municipi"] = codi5.map(mun_codi5_to_6)
    egif = egif.dropna(subset=["codi_municipi"]).copy()
    egif["codi_municipi"] = egif["codi_municipi"].astype(int)

    det = pd.to_datetime(egif["deteccion"], errors="coerce")
    arr = pd.to_datetime(egif["llegadapmt"], errors="coerce")
    resp_min = (arr - det).dt.total_seconds() / 60.0
    egif["resp_min"] = resp_min.where((resp_min >= 1) & (resp_min <= 240))

    egif["is_112"] = (egif["primeranotificaciondesde112"].str.lower() == "true").astype(float)
    arb = pd.to_numeric(egif["superficiearboladatotal"], errors="coerce").fillna(0.0)
    egif["te_arbrat"] = (arb > 0).astype(float)
    egif["espai_prot"] = (egif["afectoespacionnatprot"].str.lower() == "true").astype(float)

    # Suavitzat bayesià (m=10): (sum + m * prior) / (n + m)
    m = 10.0
    g_resp = float(egif["resp_min"].median())
    g_112 = float(egif["is_112"].mean())
    g_arb = float(egif["te_arbrat"].mean())
    g_prot = float(egif["espai_prot"].mean())

    agg = egif.groupby("codi_municipi").agg(
        n=("anio", "size"),
        n_resp=("resp_min", "count"),
        med_resp=("resp_min", "median"),
        sum_112=("is_112", "sum"),
        sum_arb=("te_arbrat", "sum"),
        sum_prot=("espai_prot", "sum"),
    ).reset_index()

    agg["egif_temps_resposta_med"] = (
        agg["n_resp"] * agg["med_resp"].fillna(g_resp) + m * g_resp
    ) / (agg["n_resp"] + m)
    agg["egif_pct_112"] = (agg["sum_112"] + m * g_112) / (agg["n"] + m)
    agg["egif_pct_bosc_arbrat"] = (agg["sum_arb"] + m * g_arb) / (agg["n"] + m)
    agg["egif_pct_espai_protegit"] = (agg["sum_prot"] + m * g_prot) / (agg["n"] + m)
    agg["egif_log_incendis_hist"] = np.log1p(agg["n"])

    print(f"EGIF priors (1995-2010, pre-dataset): {len(egif):,} incendis -> {len(agg)} municipis")
    return agg[["codi_municipi", "egif_temps_resposta_med", "egif_pct_112",
                "egif_pct_bosc_arbrat", "egif_pct_espai_protegit", "egif_log_incendis_hist"]]


def load_municipis():
    """Coordenades del cap de municipi + altitud, superfície, població, orografia, Bombers i EGIF."""
    caps = pd.read_csv(DATA_RAW / "municipis_coordenades.csv", dtype=str)
    caps = caps[["Codi municipi", "Municipi", "Codi comarca", "Comarca", "Latitud", "Longitud"]].copy()
    caps.columns = ["codi_municipi", "municipi", "codi_comarca", "comarca", "lat", "lon"]
    caps["codi_comarca"] = caps["codi_comarca"].astype(int).replace(REMAP_COMARCA_ESTACIO)

    ens = pd.read_csv(DATA_RAW / "ens_locals.csv", dtype=str)
    ens = ens[ens["TIPUS_ENS"] == "Municipis"][
        ["CODI_6", "CODI_5", "ALÇADA", "SUPERFICIE", "POBLACIO", "UBICACIO_OROGRAFICA", "REGIM_MUNTANYA"]
    ].copy()
    ens.columns = ["codi_municipi", "codi_5", "altitud_municipi", "superficie_km2",
                   "poblacio", "ubicacio_orografica", "regim_muntanya"]

    mun = caps.merge(ens, on="codi_municipi", how="left")
    mun["codi_municipi"] = mun["codi_municipi"].astype(int)
    for c in ["lat", "lon", "altitud_municipi", "superficie_km2", "poblacio"]:
        mun[c] = pd.to_numeric(mun[c], errors="coerce")
    mun["densitat_poblacio"] = mun["poblacio"] / mun["superficie_km2"]
    mun["log_densitat"] = np.log10(mun["densitat_poblacio"] + 1)
    mun["log_superficie"] = np.log10(mun["superficie_km2"] + 1)
    mun["es_muntanya"] = ((mun["ubicacio_orografica"] == "Muntanya") | (mun["regim_muntanya"] == "S")).astype(int)
    mun["es_costa"] = (mun["ubicacio_orografica"] == "Costa").astype(int)

    # Distància al Parc de Bombers més proper i densitat de parcs (< 20 km)
    parcs_path = DATA_RAW / "parcs_bombers.csv"
    if parcs_path.exists():
        parcs = pd.read_csv(parcs_path, dtype=str)
        parcs["latitud"] = pd.to_numeric(parcs["latitud"], errors="coerce")
        parcs["longitud"] = pd.to_numeric(parcs["longitud"], errors="coerce")
        parcs = parcs.dropna(subset=["latitud", "longitud"])
        d_bom = distancies_km(mun["lat"], mun["lon"], parcs["latitud"], parcs["longitud"])
        mun["dist_bombers_km"] = d_bom.min(axis=1)
        mun["n_bombers_20km"] = (d_bom <= 20.0).sum(axis=1)
        print(f"Parcs de Bombers: {len(parcs)} parcs -> distància mediana municipi = {mun['dist_bombers_km'].median():.1f} km")
    else:
        mun["dist_bombers_km"] = np.nan
        mun["n_bombers_20km"] = np.nan

    # Priors estructurals EGIF (estrictament anys <= ANY_FI_TRAIN)
    codi5_to_6 = dict(zip(mun["codi_5"].dropna().str.zfill(5), mun.loc[mun["codi_5"].notna(), "codi_municipi"]))
    egif_priors = load_egif_priors(codi5_to_6)
    if len(egif_priors) > 0:
        mun = mun.merge(egif_priors, on="codi_municipi", how="left")
        for c in ["egif_temps_resposta_med", "egif_pct_112", "egif_pct_bosc_arbrat", "egif_pct_espai_protegit"]:
            mun[c] = mun[c].fillna(mun[c].median())
        mun["egif_log_incendis_hist"] = mun["egif_log_incendis_hist"].fillna(0.0)

    return mun


def load_meteo_estacio_dia():
    """Taula ampla: una fila per (estació, dia) i una columna per variable."""
    parts = []
    for codi, nom in XEMA_VARIABLES.items():
        path = DATA_RAW / f"xema_{codi}_{nom}.parquet"
        if not path.exists():
            continue
        df = pd.read_parquet(path)
        df["variable"] = nom
        parts.append(df)
    llarg = pd.concat(parts, ignore_index=True)
    ample = llarg.pivot_table(index=["codi_estacio", "data_lectura"], columns="variable",
                              values="valor", aggfunc="mean").reset_index()
    ample = ample.rename(columns={"data_lectura": "data"})
    ample.columns.name = None

    for c in ["vent_mitja_10m", "vent_mitja_6m", "vent_mitja_2m",
              "ratxa_max_10m", "ratxa_max_6m", "ratxa_max_2m",
              "dir_vent_10m", "dir_vent_6m", "dir_vent_2m",
              "temp_min", "hr_max", "radiacio_solar"]:
        if c not in ample.columns:
            ample[c] = np.nan

    # Normalització d'altura del vent a 10 m: prioritat 10 m -> 6 m escalat -> 2 m escalat
    ample["vent_mitja"] = (
        ample["vent_mitja_10m"]
        .fillna(ample["vent_mitja_6m"] * WIND_SCALE_6M)
        .fillna(ample["vent_mitja_2m"] * WIND_SCALE_2M)
    )
    ample["ratxa_max"] = (
        ample["ratxa_max_10m"]
        .fillna(ample["ratxa_max_6m"] * WIND_SCALE_6M)
        .fillna(ample["ratxa_max_2m"] * WIND_SCALE_2M)
    )
    dir_vent = ample["dir_vent_10m"].fillna(ample["dir_vent_6m"]).fillna(ample["dir_vent_2m"])
    rad = np.radians(dir_vent)
    # Components vectorials del vent (direcció meteorològica = d'on bufa):
    # vent_nord > 0 = Tramuntana (N), vent_oest > 0 = Ponent (W); NW (Mestral) té tots dos > 0.
    ample["vent_nord"] = ample["vent_mitja"] * np.cos(rad)
    ample["vent_oest"] = -ample["vent_mitja"] * np.sin(rad)

    drop_cols = ["vent_mitja_10m", "vent_mitja_6m", "vent_mitja_2m",
                 "ratxa_max_10m", "ratxa_max_6m", "ratxa_max_2m",
                 "dir_vent_10m", "dir_vent_6m", "dir_vent_2m"]
    return ample.drop(columns=[c for c in drop_cols if c in ample.columns])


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
    """Sèrie diària completa de cada estació. Guarda flags de dada real de T/HR i de vent."""
    dies = pd.date_range(meteo_est["data"].min(), meteo_est["data"].max(), freq="D")
    graella = pd.MultiIndex.from_product([sorted(est["codi_estacio"]), dies],
                                         names=["codi_estacio", "data"]).to_frame(index=False)
    graella = graella.merge(est[["codi_estacio", "codi_comarca"]], on="codi_estacio", how="left")
    out = graella.merge(meteo_est[["codi_estacio", "data"] + METEO_COLS], on=["codi_estacio", "data"], how="left")
    out["dada_real"] = out["temp_max"].notna() & out["hr_min"].notna()
    out["dada_vent"] = out["vent_mitja"].notna()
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

    # Dies de calor (>= 30 °C) i sequedat extrema (HR <= 30 %) en els 7 dies anteriors
    meteo["_calor"] = (meteo["temp_max"] >= 30.0).astype(float)
    meteo["_sec"] = (meteo["hr_min"] <= 30.0).astype(float)
    meteo["dies_calor_7d"] = g["_calor"].transform(lambda s: s.shift(1).rolling(7, min_periods=5).sum())
    meteo["dies_secs_7d"] = g["_sec"].transform(lambda s: s.shift(1).rolling(7, min_periods=5).sum())
    meteo = meteo.drop(columns=["_calor", "_sec"])

    def dies_sense_pluja(s):
        plou = (s.shift(1) >= 1.0)
        grups = plou.cumsum()
        comptador = (~plou).groupby(grups).cumsum()
        return comptador.where(grups > 0)

    meteo["dies_sense_pluja"] = g["precipitacio"].transform(dies_sense_pluja)
    return meteo


def afegir_fwi(meteo, clau):
    """Calcula el FWI de cada sèrie (comarca o estació)."""
    meteo = meteo.sort_values([clau, "data"]).reset_index(drop=True)
    entrades = {c: meteo.pivot(index="data", columns=clau, values=c).ffill().bfill()
                for c in ["temp_max", "hr_min", "vent_mitja"]}
    entrades["precipitacio"] = meteo.pivot(index="data", columns=clau, values="precipitacio").fillna(0)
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


def afegir_anomalies_estacionals(meteo_e):
    """Anomalies respecte de la climatologia mensual de cada estació (calculada NOMÉS al train)."""
    meteo_e["mes"] = meteo_e["data"].dt.month
    train_mask = meteo_e["data"].dt.year <= ANY_FI_TRAIN
    clim = (meteo_e.loc[train_mask]
            .groupby(["codi_estacio", "mes"])[["temp_max", "hr_min", "fwi"]]
            .mean()
            .rename(columns={"temp_max": "_clim_tmax", "hr_min": "_clim_hrmin", "fwi": "_clim_fwi"})
            .reset_index())
    meteo_e = meteo_e.merge(clim, on=["codi_estacio", "mes"], how="left")
    meteo_e["temp_max_anom"] = meteo_e["temp_max"] - meteo_e["_clim_tmax"]
    meteo_e["hr_min_anom"] = meteo_e["hr_min"] - meteo_e["_clim_hrmin"]
    meteo_e["fwi_anom"] = meteo_e["fwi"] - meteo_e["_clim_fwi"]
    return meteo_e.drop(columns=["mes", "_clim_tmax", "_clim_hrmin", "_clim_fwi"])


def load_incendis_egif(mun):
    """Carrega els incendis de Catalunya 2011-2022 directament de l'EGIF (fila a fila),
    obtenint coordenades exactes d'ignició, hora exacta de detecció i tipus de detector.
    Totes les variables d'entrada extretes són estrictament conegudes en el moment de l'avís."""
    path = DATA_RAW / "egif_pif_1968_2023.csv.gz"
    cols = ["idpif", "anio", "idprovincia", "idmunicipio", "latitud", "longitud", "deteccion",
            "primeranotificaciondesde112", "iddetectadopor", "puntosinicioincendio",
            "superficiearboladatotal", "superficienoarboladatotal",
            "superficienoarboladaagricola", "superficienoarboladaotras"]
    egif = pd.read_csv(path, sep=";", usecols=cols, dtype=str, low_memory=False)
    egif = egif[egif["idprovincia"].isin(["8", "17", "25", "43"])].copy()
    egif["anio"] = pd.to_numeric(egif["anio"], errors="coerce")
    egif = egif[(egif["anio"] >= 2011) & (egif["anio"] <= 2022)].copy()

    codi5 = egif["idprovincia"].str.zfill(2) + egif["idmunicipio"].str.zfill(3)
    mun_map = mun.dropna(subset=["codi_5"]).copy()
    mun_map["codi_5"] = mun_map["codi_5"].str.zfill(5)
    mun_lookup = mun_map.drop_duplicates("codi_5")[["codi_5", "codi_municipi", "municipi", "codi_comarca", "comarca"]]
    egif["codi_5"] = codi5
    f = egif.merge(mun_lookup, on="codi_5", how="inner")

    det = pd.to_datetime(f["deteccion"], errors="coerce")
    f["data"] = det.dt.normalize()
    f["hora_det"] = det.dt.hour + det.dt.minute / 60.0
    f["hora_sin"] = np.sin(2 * np.pi * f["hora_det"] / 24.0)
    f["hora_cos"] = np.cos(2 * np.pi * f["hora_det"] / 24.0)
    doy = det.dt.day_of_year
    # Hora aproximada de posta de sol a Catalunya (~41.5° N) -> hores de llum/calor restants
    posta_sol = 18.0 + 1.8 * np.sin(2 * np.pi * (doy - 80) / 365.25)
    f["hores_fins_posta"] = np.clip(posta_sol - f["hora_det"], 0.0, 14.0)

    f["detectat_112"] = (f["primeranotificaciondesde112"].str.lower() == "true").astype(int)
    f["detectat_vigilancia"] = (f["iddetectadopor"] == "2").astype(int)
    f["detectat_patrulla"] = f["iddetectadopor"].isin(["1", "3", "6"]).astype(int)
    f["n_punts_inici"] = pd.to_numeric(f["puntosinicioincendio"], errors="coerce").fillna(1.0).clip(1.0, 5.0)

    f["lat_incendi"] = pd.to_numeric(f["latitud"], errors="coerce")
    f["lon_incendi"] = pd.to_numeric(f["longitud"], errors="coerce")
    f["ha_arbrades"] = pd.to_numeric(f["superficiearboladatotal"], errors="coerce").fillna(0.0)
    f["ha_no_arbrades"] = pd.to_numeric(f["superficienoarboladatotal"], errors="coerce").fillna(0.0)
    ha_agr = pd.to_numeric(f["superficienoarboladaagricola"], errors="coerce").fillna(0.0)
    ha_otr = pd.to_numeric(f["superficienoarboladaotras"], errors="coerce").fillna(0.0)
    f["ha_no_forestal"] = ha_agr + ha_otr
    f["ha_forestal"] = f["ha_arbrades"] + f["ha_no_arbrades"]
    f["codi_provincia"] = f["idprovincia"].astype(int)

    keep = ["data", "codi_comarca", "comarca", "codi_municipi", "municipi", "codi_provincia",
            "ha_arbrades", "ha_no_arbrades", "ha_no_forestal", "ha_forestal",
            "lat_incendi", "lon_incendi", "hora_det", "hora_sin", "hora_cos", "hores_fins_posta",
            "detectat_112", "detectat_vigilancia", "detectat_patrulla", "n_punts_inici"]
    return f[keep].dropna(subset=["data", "lat_incendi", "lon_incendi"]).reset_index(drop=True)


def afegir_activitat_recent(f):
    """Incendis recents (sense comptar el mateix dia): comarca (7d) i Catalunya (3d i 7d)."""
    diari = f.groupby(["codi_comarca", "data"]).size().rename("n").reset_index()
    dies = pd.date_range(f["data"].min() - pd.Timedelta(days=7), f["data"].max(), freq="D")
    graella = pd.MultiIndex.from_product([diari["codi_comarca"].unique(), dies],
                                         names=["codi_comarca", "data"]).to_frame(index=False)
    graella = graella.merge(diari, on=["codi_comarca", "data"], how="left").fillna({"n": 0})
    graella = graella.sort_values(["codi_comarca", "data"])
    graella["incendis_comarca_7d"] = (graella.groupby("codi_comarca")["n"]
                                      .transform(lambda s: s.shift(1).rolling(7, min_periods=1).sum()))
    f = f.merge(graella[["codi_comarca", "data", "incendis_comarca_7d"]],
                on=["codi_comarca", "data"], how="left")

    # Activitat global a Catalunya els 3 i 7 dies anteriors (saturació de recursos Bombers)
    cat = f.groupby("data").size().reindex(dies, fill_value=0)
    cat_df = pd.DataFrame({
        "data": dies,
        "incendis_cat_3d": cat.shift(1).rolling(3, min_periods=1).sum().to_numpy(),
        "incendis_cat_7d": cat.shift(1).rolling(7, min_periods=1).sum().to_numpy(),
    })
    return f.merge(cat_df, on="data", how="left")


def estacions_candidates(mun, est):
    """Per a cada municipi, estacions a menys de DIST_MAX_ESTACIO_KM ordenades per distància efectiva 3D."""
    d = distancies_km(mun["lat"], mun["lon"], est["lat"], est["lon"])
    alt_m = mun["altitud_municipi"].to_numpy()[:, None]
    alt_e = est["altitud"].to_numpy()[None, :]
    alt_diff = np.nan_to_num(alt_m - alt_e, nan=0.0)
    # 100 m de desnivell penalitzen tant com 1 km horitzontal
    d_eff = np.sqrt(d ** 2 + (np.abs(alt_diff) / 100.0) ** 2)

    files = []
    for i, codi in enumerate(mun["codi_municipi"]):
        valid = np.where(d[i] <= DIST_MAX_ESTACIO_KM)[0]
        ordre = valid[np.argsort(d_eff[i, valid])]
        for j in ordre:
            files.append((codi, est["codi_estacio"].iloc[j], d[i, j], d_eff[i, j], est["altitud"].iloc[j]))
    return pd.DataFrame(files, columns=["codi_municipi", "codi_estacio", "dist_estacio_km",
                                        "dist_eff_km", "altitud_estacio"])


def calcular_vpd(temp_c, hr_pct):
    """Dèficit de pressió de vapor (kPa, fórmula de Tetens): poder dessecant real de l'aire."""
    es = 0.6108 * np.exp(17.27 * temp_c / (temp_c + 237.3))
    return np.maximum(es * (1.0 - np.clip(hr_pct, 0, 100) / 100.0), 0.0)


def estacions_candidates_incendis(f, est):
    """Per a cada incendi (coordenades exactes d'ignició), estacions XEMA a menys de DIST_MAX_ESTACIO_KM."""
    d = distancies_km(f["lat_incendi"], f["lon_incendi"], est["lat"], est["lon"])
    alt_m = f["altitud_municipi"].to_numpy()[:, None]
    alt_e = est["altitud"].to_numpy()[None, :]
    alt_diff = np.nan_to_num(alt_m - alt_e, nan=0.0)
    d_eff = np.sqrt(d ** 2 + (np.abs(alt_diff) / 100.0) ** 2)

    rows = []
    est_codes = est["codi_estacio"].to_numpy()
    est_alts = est["altitud"].to_numpy()
    ids = f["id_incendi"].to_numpy()
    for i in range(len(f)):
        valid = np.where(d[i] <= DIST_MAX_ESTACIO_KM)[0]
        if len(valid) == 0:
            valid = np.array([int(np.argmin(d[i]))])
        ordre = valid[np.argsort(d_eff[i, valid])][:8]
        for j in ordre:
            rows.append((ids[i], est_codes[j], d[i, j], d_eff[i, j], est_alts[j]))
    return pd.DataFrame(rows, columns=["id_incendi", "codi_estacio", "dist_estacio_km",
                                       "dist_eff_km", "altitud_estacio"])


def afegir_estacio_propera(f, cand_inc, meteo_est):
    """Per a cada incendi, assigna l'estació més propera (3D, coordenades exactes d'ignició)
    amb T/HR reals i l'estació més propera amb VENT real, i recalcula ISI/FWI."""
    vars_all = VARS_ESTACIO + ["temp_max_anom", "hr_min_anom", "fwi_anom"]
    cols = ["codi_estacio", "data", "dada_real", "dada_vent"] + vars_all
    parelles = (f[["id_incendi", "data"]]
                .merge(cand_inc, on="id_incendi", how="inner")
                .merge(meteo_est[cols], on=["codi_estacio", "data"], how="inner"))

    # 1. Millor estació per T/HR/pluja/FWI (ordenada per distància efectiva 3D)
    millor = (parelles[parelles["dada_real"]]
              .sort_values(["id_incendi", "dist_eff_km"])
              .drop_duplicates("id_incendi"))
    millor = millor.rename(columns={c: f"{c}_est" for c in vars_all})
    f = f.merge(millor[["id_incendi", "codi_estacio", "dist_estacio_km", "altitud_estacio"]
                       + [f"{c}_est" for c in vars_all]],
                on="id_incendi", how="left")
    f["meteo_estacio_propera"] = f["codi_estacio"].notna()

    # 2. Millor estació amb VENT real (ordenada per distància horitzontal)
    millor_vent = (parelles[parelles["dada_vent"]]
                   .sort_values(["id_incendi", "dist_estacio_km"])
                   .drop_duplicates("id_incendi"))
    vent_map = millor_vent.set_index("id_incendi")[WIND_VARS]
    n_vent_real = f["id_incendi"].isin(vent_map.index).mean()
    print(f"Incendis amb estació XEMA propera amb VENT real aquell dia: {n_vent_real:.1%}")
    for c in WIND_VARS:
        f[f"{c}_est"] = f["id_incendi"].map(vent_map[c]).fillna(f[f"{c}_est"])

    # Fallback a comarca si no hi ha estació propera
    for c in VARS_ESTACIO:
        if c in f.columns:
            f[f"{c}_est"] = f[f"{c}_est"].fillna(f[c])
    f["dist_estacio_km"] = f["dist_estacio_km"].fillna(DIST_MAX_ESTACIO_KM)

    # Recalcula ISI i FWI amb el vent real de l'estació de vent
    w_kmh = np.maximum(f["vent_mitja_est"].to_numpy() * 3.6, 0.0)
    f["isi_est"] = isi(f["ffmc_est"].to_numpy(), w_kmh)
    f["fwi_est"] = fwi(f["isi_est"].to_numpy(), bui(f["dmc_est"].to_numpy(), f["dc_est"].to_numpy()))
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

    print("Sèries completes per estació (finestres, FWI i anomalies)...")
    meteo_e = meteo_estacio_completa(meteo_est, est, meteo)
    meteo_e = afegir_finestres(meteo_e, "codi_estacio")
    meteo_e = afegir_fwi(meteo_e, "codi_estacio")
    meteo_e = afegir_anomalies_estacionals(meteo_e)
    save_cols = ["codi_estacio", "data", "dada_real", "dada_vent"] + VARS_ESTACIO + ["temp_max_anom", "hr_min_anom", "fwi_anom"]
    float_cols = VARS_ESTACIO + ["temp_max_anom", "hr_min_anom", "fwi_anom"]
    meteo_e[save_cols].astype({c: "float32" for c in float_cols}).to_parquet(
        DATA_PROCESSED / "meteo_estacio_dia.parquet", index=False)
    print(f"Meteo per estació i dia: {len(meteo_e):,} files ({meteo_e['dada_real'].mean():.0%} T/HR reals, "
          f"{meteo_e['dada_vent'].mean():.0%} vent real)")

    f = load_incendis_egif(mun)
    n0 = len(f)
    f = f.dropna(subset=["ha_forestal"]).reset_index(drop=True)
    print(f"Incendis EGIF (2011-2022): {n0} files, {n0 - len(f)} eliminades per no tenir hectàrees")
    f["id_incendi"] = np.arange(len(f))

    f = afegir_activitat_recent(f)
    df = f.merge(meteo.drop(columns=["codi_provincia"]), on=["codi_comarca", "data"], how="left")

    mun_cols = ["codi_municipi", "lat", "lon", "altitud_municipi", "densitat_poblacio",
                "log_densitat", "log_superficie", "es_muntanya", "es_costa",
                "dist_bombers_km", "n_bombers_20km"]
    egif_cols = [c for c in ["egif_temps_resposta_med", "egif_pct_112", "egif_pct_bosc_arbrat",
                             "egif_pct_espai_protegit", "egif_log_incendis_hist"] if c in mun.columns]
    df = df.merge(mun[mun_cols + egif_cols], on="codi_municipi", how="left")

    # Distància exacta de la ignició al nucli urbà (cap de municipi) i als Parcs de Bombers
    d_nucli = distancies_km(df["lat_incendi"], df["lon_incendi"], df["lat"], df["lon"])
    df["dist_nucli_urba_km"] = np.diag(d_nucli)
    parcs_path = DATA_RAW / "parcs_bombers.csv"
    if parcs_path.exists():
        parcs = pd.read_csv(parcs_path, dtype=str)
        parcs["latitud"] = pd.to_numeric(parcs["latitud"], errors="coerce")
        parcs["longitud"] = pd.to_numeric(parcs["longitud"], errors="coerce")
        parcs = parcs.dropna(subset=["latitud", "longitud"])
        d_bom_inc = distancies_km(df["lat_incendi"], df["lon_incendi"], parcs["latitud"], parcs["longitud"])
        df["dist_bombers_incendi_km"] = d_bom_inc.min(axis=1)
        df["n_bombers_20km_incendi"] = (d_bom_inc <= 20.0).sum(axis=1)
        print(f"Distància mediana ignició -> Parc de Bombers: {df['dist_bombers_incendi_km'].median():.1f} km | "
              f"ignició -> nucli urbà: {df['dist_nucli_urba_km'].median():.1f} km")

    candidates = estacions_candidates(mun, est)
    cand_inc = estacions_candidates_incendis(df, est)
    df = afegir_estacio_propera(df, cand_inc, meteo_e)

    # Ajust de temperatura per diferència d'altitud entre el municipi i l'estació (-6.5 °C / km)
    alt_diff = np.clip((df["altitud_municipi"] - df["altitud_estacio"]).fillna(0.0), -1500.0, 1500.0)
    df["temp_max_est"] = df["temp_max_est"] - LAPSE_RATE_C_PER_M * alt_diff
    df["temp_min_est"] = df["temp_min_est"] - LAPSE_RATE_C_PER_M * alt_diff

    # Variables físiques derivades
    df["vpd_est"] = calcular_vpd(df["temp_max_est"], df["hr_min_est"])
    df["amplitud_termica_est"] = df["temp_max_est"] - df["temp_min_est"]
    df["ratio_ratxa_est"] = df["ratxa_max_est"] / (df["vent_mitja_est"].clip(lower=0) + 0.5)
    df["log_fwi_est"] = np.log1p(df["fwi_est"].clip(lower=0))
    df["log_isi_est"] = np.log1p(df["isi_est"].clip(lower=0))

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

    # Taules auxiliars per a l'app
    mun.to_csv(DATA_PROCESSED / "municipis.csv", index=False)
    candidates.to_csv(DATA_PROCESSED / "estacions_candidates.csv", index=False)

    print(f"Dataset final: {df.shape[0]} incendis x {df.shape[1]} columnes")
    print(f"Incendis grans (>= {LLINDAR_HA} ha): {df['incendi_gran'].sum()} ({df['incendi_gran'].mean():.1%})")
    print(f"Incendis amb meteo de la província: {df['meteo_de_provincia'].mean():.1%}")
    print(f"Incendis amb estació XEMA a menys de {DIST_MAX_ESTACIO_KM} km: "
          f"{df['meteo_estacio_propera'].mean():.1%} "
          f"(distància mediana {df.loc[df['meteo_estacio_propera'], 'dist_estacio_km'].median():.1f} km)")
    na_s = df.isna().sum()[lambda s: s > 0]
    print("Valors que falten per columna:")
    print(na_s.to_string() if len(na_s) else "Cap")


if __name__ == "__main__":
    main()
