# -*- coding: utf-8 -*-
"""Demo del producte: alerta d'incendi gran en el moment de l'avís.

Executar des de l'arrel del projecte:  streamlit run src/app.py

L'app fa servir el model escollit entrenat només amb 2011-2021 i CALIBRAT (06_calibracio.py),
de manera que qualsevol exemple del 2022-2024 és un incendi que el model no ha vist mai i la
sortida es pot llegir com una probabilitat real.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, MODELS
from features import nom
from fwi import bui, dc_dia, dmc_dia, ffmc_dia, fwi, isi

st.set_page_config(page_title="Alerta d'incendi gran", layout="wide")


@st.cache_resource
def carregar_model():
    meta = json.loads((MODELS / "model_meta.json").read_text(encoding="utf-8"))
    return joblib.load(MODELS / "model_calibrat.joblib"), meta


@st.cache_data
def carregar_dades():
    incendis = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
    municipis = pd.read_csv(DATA_PROCESSED / "municipis.csv")
    candidates = pd.read_csv(DATA_PROCESSED / "estacions_candidates.csv")
    meteo_est = pd.read_parquet(DATA_PROCESSED / "meteo_estacio_dia.parquet")
    meteo_com = pd.read_parquet(DATA_PROCESSED / "meteo_comarca_dia.parquet")
    return incendis, municipis, candidates, meteo_est, meteo_com


@st.cache_data
def probabilitats_historiques(_model, incendis, features):
    return _model.predict_proba(incendis[features])[:, 1]


model, meta = carregar_model()
incendis, municipis, candidates, meteo_est, meteo_com = carregar_dades()
FEATURES = meta["features"]
SUFIX = "_est" if "temp_max_est" in FEATURES else ""
hist = probabilitats_historiques(model, incendis, FEATURES)
cal = meta["calibracio"]
llindar = cal["llindar"]
# Perfil de referència per a l'explicació: la mediana de cada variable als incendis del train
referencia = incendis[incendis["any"] <= ANY_FI_TRAIN][FEATURES].median(numeric_only=True)

st.title("Alerta d'incendi gran")
st.caption("Quan entra l'avís d'un incendi forestal, estima la probabilitat que superi 1 hectàrea a partir de la "
           "meteorologia de l'estació XEMA més propera, l'índex de risc FWI, la sequera acumulada i les "
           "característiques del municipi. Dades: Bombers / DACC, Meteocat (XEMA), Idescat.")

with st.sidebar:
    st.header("Avís d'incendi")
    comarques = sorted(municipis["comarca"].unique())
    comarca = st.selectbox("Comarca", comarques, index=comarques.index("Bages"))
    munis = municipis[municipis["comarca"] == comarca].sort_values("municipi")
    noms_munis = list(munis["municipi"])
    per_defecte = noms_munis.index("el Pont de Vilomara i Rocafort") if "el Pont de Vilomara i Rocafort" in noms_munis else 0
    municipi = st.selectbox("Municipi", noms_munis, index=per_defecte)
    data = st.date_input("Data", value=pd.Timestamp("2022-07-17"),
                         min_value=incendis["data"].min().date(), max_value=incendis["data"].max().date())
    st.caption("Les condicions es carreguen de les dades reals d'aquell dia. "
               "Després les podeu modificar per simular escenaris.")

data = pd.Timestamp(data)
mun = munis[munis["municipi"] == municipi].iloc[0]

# Estació més propera que va mesurar aquell dia (la mateixa regla que a 02_build_dataset.py)
cand = candidates[candidates["codi_municipi"] == mun["codi_municipi"]]
dia = meteo_est[(meteo_est["data"] == data) & meteo_est["codi_estacio"].isin(cand["codi_estacio"])]
dia = dia[dia["dada_real"]].merge(cand, on="codi_estacio").sort_values("dist_estacio_km")
if dia.empty:
    st.error("Cap estació XEMA propera té dades per a aquest municipi i data.")
    st.stop()
fila = dia.iloc[0]
abans = meteo_est[(meteo_est["codi_estacio"] == fila["codi_estacio"]) & (meteo_est["data"] == data - pd.Timedelta(days=1))]
codis_ahir = abans.iloc[0] if not abans.empty else fila

codi_comarca = int(mun["codi_comarca"])
previs = incendis[(incendis["codi_comarca"] == codi_comarca) & (incendis["data"] >= data - pd.Timedelta(days=7))
                  & (incendis["data"] < data)]
clau = f"{mun['codi_municipi']}_{data.date()}"


def slider(col, minim, maxim, pas, fmt="%.1f"):
    valor = float(np.clip(np.nan_to_num(fila[col], nan=(minim + maxim) / 2), minim, maxim))
    return st.slider(nom(col), minim, maxim, valor, pas, format=fmt, key=f"{col}_{clau}")


tab_pred, tab_model, tab_casos = st.tabs(["Predicció", "Com funciona el model", f"Grans incendis {meta['test_anys']}"])

with tab_pred:
    c1, c2 = st.columns([1, 1.3])
    with c1:
        st.subheader("Condicions del dia")
        st.caption(f"Estació XEMA {fila['codi_estacio']} a {fila['dist_estacio_km']:.1f} km del municipi")
        x = {
            "temp_max": slider("temp_max", -5.0, 45.0, 0.5),
            "hr_min": slider("hr_min", 0.0, 100.0, 1.0),
            "vent_mitja": slider("vent_mitja", 0.0, 15.0, 0.1),
            "ratxa_max": slider("ratxa_max", 0.0, 35.0, 0.5),
            "precipitacio": slider("precipitacio", 0.0, 100.0, 0.5),
        }
        with st.expander("Detalls de l'avís i ubicació (v4)", expanded=True):
            hora_det = st.slider("Hora de detecció", 0.0, 23.5, 14.0, 0.5, format="%.1f h", key=f"hora_{clau}")
            font_det = st.selectbox("Font de l'avís", ["112 (ciutadà)", "Punt de vigilància", "Patrulla / Agents / Bombers"],
                                    key=f"font_{clau}")
            dist_nucli = st.slider("Distància al nucli urbà (km)", 0.0, 20.0, 2.0, 0.5, format="%.1f km", key=f"nucli_{clau}")
            dist_bombers_def = float(np.clip(mun.get("dist_bombers_km", 5.0), 0.0, 40.0))
            dist_bombers = st.slider("Distància al Parc de Bombers (km)", 0.0, 40.0, dist_bombers_def, 0.5,
                                     format="%.1f km", key=f"bomb_{clau}")
            n_bombers_def = int(mun.get("n_bombers_20km", 3))
            n_bombers = st.number_input("Parcs de Bombers a < 20 km", 0, 25, n_bombers_def, key=f"nbomb_{clau}")
            c_lat, c_lon = st.columns(2)
            lat_inc = c_lat.number_input("Latitud ignició", 40.4, 42.9, float(mun["lat"]), step=0.01, format="%.4f", key=f"lat_{clau}")
            lon_inc = c_lon.number_input("Longitud ignició", 0.1, 3.4, float(mun["lon"]), step=0.01, format="%.4f", key=f"lon_{clau}")
        with st.expander("Sequera dels dies anteriors"):
            x["balanc_hidric_30d"] = slider("balanc_hidric_30d", -250.0, 250.0, 5.0)
            x["pluja_7d"] = slider("pluja_7d", 0.0, 200.0, 1.0)
            x["pluja_30d"] = slider("pluja_30d", 0.0, 300.0, 1.0)
            x["pluja_90d"] = slider("pluja_90d", 0.0, 600.0, 5.0)
            x["dies_sense_pluja"] = slider("dies_sense_pluja", 0.0, 120.0, 1.0, "%d")
            incendis_7d = st.number_input(nom("incendis_comarca_7d"), 0, 50, len(previs), key=f"inc_{clau}")

    # El FWI del dia es recalcula a partir dels codis d'ahir i de les condicions dels controls,
    # així respon als canvis de temperatura, humitat, vent i pluja
    T, H, W, r = (np.array([x[c]]) for c in ["temp_max", "hr_min", "vent_mitja", "precipitacio"])
    W = W * 3.6
    codis = {"ffmc": ffmc_dia(np.array([codis_ahir["ffmc"]]), T, H, W, r),
             "dmc": dmc_dia(np.array([codis_ahir["dmc"]]), T, H, r, data.month),
             "dc": dc_dia(np.array([codis_ahir["dc"]]), T, r, data.month)}
    codis["isi"] = isi(codis["ffmc"], W)
    codis["fwi"] = fwi(codis["isi"], bui(codis["dmc"], codis["dc"]))
    x.update({k: float(v[0]) for k, v in codis.items()})

    doy = data.dayofyear
    entrada = {f"{k}{SUFIX}": v for k, v in x.items()}
    # Omplim automàticament les variables addicionals de l'estació (p. ex. radiació, vent dir., Tmin, HRmax)
    for col in ["temp_min", "hr_max", "radiacio_solar", "vent_nord", "vent_oest"]:
        if col in fila.index and f"{col}{SUFIX}" not in entrada:
            entrada[f"{col}{SUFIX}"] = float(fila[col])
    if f"temp_min{SUFIX}" in entrada:
        entrada[f"amplitud_termica{SUFIX}"] = entrada[f"temp_max{SUFIX}"] - entrada[f"temp_min{SUFIX}"]
    # Variables del municipi (altitud, densitat, coordenades, parcs de Bombers i priors EGIF)
    for col in ["altitud_municipi", "lat", "lon", "log_superficie", "es_muntanya", "es_costa",
                "dist_bombers_km", "n_bombers_20km", "egif_temps_resposta_med", "egif_pct_112",
                "egif_pct_bosc_arbrat", "egif_pct_espai_protegit", "egif_log_incendis_hist"]:
        if col in mun.index:
            entrada[col] = mun[col]
    entrada.update({"dist_estacio_km": fila["dist_estacio_km"], "incendis_comarca_7d": incendis_7d,
                    "dia_any_sin": np.sin(2 * np.pi * doy / 365.25), "dia_any_cos": np.cos(2 * np.pi * doy / 365.25),
                    "cap_de_setmana": int(data.dayofweek >= 5),
                    "log_densitat": np.log10(mun["densitat_poblacio"] + 1),
                    "lat_incendi": lat_inc, "lon_incendi": lon_inc,
                    "hora_det": hora_det, "hora_sin": np.sin(2 * np.pi * hora_det / 24.0),
                    "hora_cos": np.cos(2 * np.pi * hora_det / 24.0),
                    "hores_fins_posta": max(0.0, 18.0 + 1.8 * np.sin(2 * np.pi * (doy - 80) / 365.25) - hora_det),
                    "detectat_vigilancia": int(font_det == "Punt de vigilància"),
                    "detectat_patrulla": int(font_det == "Patrulla / Agents / Bombers"),
                    "detectat_112": int(font_det == "112 (ciutadà)"),
                    "dist_nucli_urba_km": dist_nucli,
                    "dist_bombers_incendi_km": dist_bombers,
                    "n_bombers_20km_incendi": int(n_bombers),
                    "comarca": incendis.loc[incendis["codi_comarca"] == codi_comarca, "comarca"].mode().iat[0]
                    if (incendis["codi_comarca"] == codi_comarca).any() else comarca})
    X = pd.DataFrame([entrada])[FEATURES]
    p = float(model.predict_proba(X)[:, 1][0])
    percentil = (hist < p).mean()

    with c2:
        st.subheader("Resultat")
        if p >= llindar:
            st.error(f"ALERTA: risc d'incendi gran ({p:.1%} de probabilitat, llindar d'alerta {llindar:.1%})")
        else:
            st.success(f"Probablement un conat ({p:.1%} de probabilitat, llindar d'alerta {llindar:.1%})")
        m = st.columns(3)
        m[0].metric("Probabilitat de superar 1 ha", f"{p:.0%}",
                    help="Probabilitat calibrada: d'entre els avisos amb aquesta probabilitat, aproximadament "
                         "aquest percentatge acaben sent incendis grans")
        m[1].metric("Respecte de la mitjana", f"x{p / meta['proporcio_grans']:.1f}",
                    help=f"La mitjana d'incendis grans és el {meta['proporcio_grans']:.0%}")
        anys_tot = f"{incendis['any'].min()}-{incendis['any'].max()}"
        m[2].metric("Percentil de risc", f"{percentil:.0%}",
                    help=f"Percentatge d'incendis del {anys_tot} amb una probabilitat més baixa que aquesta")
        st.caption(f"El llindar d'alerta ({llindar:.1%}) es va triar perquè, als anys d'entrenament, "
                   f"detectés com a mínim el {meta['criteri_llindar'].split('>=')[1].strip()} dels incendis grans.")
        cc = st.columns(3)
        cc[0].metric("FWI (índex final)", f"{x['fwi']:.0f}")
        cc[1].metric("FFMC (combustible fi)", f"{x['ffmc']:.0f}")
        cc[2].metric("DC (sequera profunda)", f"{x['dc']:.0f}")

        # Explicació local independent del model: quant canvia la probabilitat si una variable
        # pren el valor típic (la mediana del train) en lloc del valor d'aquest avís
        numeriques = [f for f in FEATURES if f in referencia.index]
        contrib = {}
        for f in numeriques:
            X2 = X.copy()
            X2[f] = referencia[f]
            contrib[nom(f).replace(" (estació)", "")] = p - float(model.predict_proba(X2)[:, 1][0])
        top = pd.Series(contrib)
        top = top.reindex(top.abs().sort_values(ascending=False).index[:8])
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.barh(top.index[::-1], 100 * top.values[::-1],
                color=["#c44e52" if v > 0 else "#4c72b0" for v in top.values[::-1]])
        ax.axvline(0, color="k", lw=0.8)
        ax.set_xlabel("Punts de probabilitat respecte d'un valor típic", fontsize=8)
        ax.set_title("Per què? (vermell augmenta el risc, blau el redueix)", fontsize=10)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig)

        reals = incendis[(incendis["codi_municipi"] == mun["codi_municipi"]) & (incendis["data"] == data)]
        if not reals.empty:
            st.markdown("**Què va passar realment aquell dia en aquest municipi:**")
            st.dataframe(reals[["municipi", "ha_forestal"]].rename(
                columns={"municipi": "Municipi", "ha_forestal": "Hectàrees forestals"}), hide_index=True)
        if data.year <= ANY_FI_TRAIN:
            st.info("Aquesta data és del període d'entrenament (2011-2021): el model ja ha vist aquests incendis.")

with tab_model:
    t = cal["test"]
    st.markdown(f"**Model:** {meta['model']} calibrat ({cal['metode']}) · variables: {meta['variables']} · "
                f"entrenat amb {meta['train_anys']} · avaluat amb {meta['test_anys']} (incendis que no ha vist)")
    m = st.columns(5)
    m[0].metric("Recall", f"{t['Recall']:.0%}", help="Dels incendis grans, quants detectem")
    m[1].metric("Precisió", f"{t['Precision']:.0%}", help="De les alertes, quantes són incendis grans")
    m[2].metric("% alertes", f"{t['% alertes']:.0%}", help="Proporció d'avisos en què saltaria l'alerta")
    m[3].metric("PR-AUC", f"{t['PR-AUC']:.2f}", help=f"Un model a l'atzar treu {meta['proporcio_grans']:.2f}")
    m[4].metric("Brier", f"{t['Brier']:.3f}", help=f"Sense calibrar: {cal['test_sense_calibrar_brier']:.3f} "
                                                   "(més baix és millor)")
    c1, c2 = st.columns(2)
    c1.image(str(FIGURES / "08_roc_pr_test.png"), caption="Comparació amb els baselines")
    c2.image(str(FIGURES / "20_bootstrap_aparellat.png"), caption="Diferències entre models (bootstrap aparellat)")
    c1.image(str(FIGURES / "18_llindar_operatiu.png"), caption="Com s'ha triat el llindar d'alerta")
    c2.image(str(FIGURES / "19_calibracio.png"), caption="Calibració de les probabilitats")
    c1.image(str(FIGURES / "21_importancies_lr_vs_gb.png"), caption="Què fa servir cada model")
    c2.image(str(FIGURES / "14_mapa_temp_humitat.png"), caption="El model vs la regla del 30")

with tab_casos:
    st.markdown("Els 10 incendis més grans del període de test. `alerta = 1` vol dir que el model "
                "hauria avisat en el moment de l'inici (`p` és la puntuació sense calibrar).")
    st.dataframe(pd.read_csv(DATA_PROCESSED / "grans_incendis_test.csv"), hide_index=True)
