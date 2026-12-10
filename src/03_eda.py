# -*- coding: utf-8 -*-
"""Pas 3: anàlisi exploratòria (EDA).

Genera els gràfics a figures/ i imprimeix les taules per a la memòria:
distribució de l'objectiu, valors que falten, estacionalitat, diferències
meteorològiques entre incendis petits i grans, correlacions i possibles biaixos.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import ANY_FI_TRAIN, DATA_PROCESSED, FIGURES, LLINDAR_HA

sns.set_theme(style="whitegrid")
pd.set_option("display.width", 200)

df = pd.read_csv(DATA_PROCESSED / "dataset_incendis.csv", parse_dates=["data"])
ETIQ = {0: "Conat (< 1 ha)", 1: "Incendi gran (>= 1 ha)"}

print("=== Mida i tipus de dades ===")
print(df.shape)
print(df.dtypes.to_string())

print("\n=== Duplicats ===")
# El dataset no té identificador d'incendi. Els duplicats exactes són conats de 0-0,14 ha
# al mateix municipi i dia (p. ex. 7 a Arenys de Munt el 24/04/2012): semblen sèries
# d'incendis diferents, no errors de càrrega. Els mantenim i ho documentem.
dups = df[df.duplicated(keep=False)]
print("Files exactament duplicades:", df.duplicated().sum(),
      f"| ha màximes dins dels duplicats: {dups['ha_forestal'].max():.2f}",
      f"| incendis grans duplicats: {dups['incendi_gran'].sum()}")
print("Mateix dia i municipi:", df.duplicated(subset=["data", "codi_municipi"]).sum(),
      "(poden ser incendis diferents el mateix dia: no els eliminem)")

print("\n=== Valors que falten ===")
print(df.isna().sum()[lambda s: s > 0].to_string() or "Cap")
print(f"Incendis amb meteo provincial (comarca sense estació o sense dades): {df['meteo_de_provincia'].mean():.1%}")
print(f"Incendis amb una estació XEMA amb dades a menys de 25 km: {df['meteo_estacio_propera'].mean():.1%}")
print("Distància a l'estació més propera amb dades (km):")
print(df["dist_estacio_km"].describe(percentiles=[.5, .9, .99]).round(1).to_string())

print("\n=== Objectiu ===")
print(df["incendi_gran"].value_counts().rename(ETIQ).to_string())
print(f"Proporció d'incendis grans: {df['incendi_gran'].mean():.1%}")
print("Un model que digués sempre 'conat' tindria una accuracy del "
      f"{1 - df['incendi_gran'].mean():.1%} sense detectar cap incendi gran.")

print("\n=== Estadístiques descriptives de les hectàrees ===")
print(df["ha_forestal"].describe(percentiles=[.5, .75, .9, .95, .99]).round(2).to_string())

# 1. Objectiu i distribució de les hectàrees (molt asimètrica: escala log)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
counts = df["incendi_gran"].map(ETIQ).value_counts()
axes[0].bar(counts.index, counts.values, color=["#4c72b0", "#c44e52"])
for i, v in enumerate(counts.values):
    axes[0].text(i, v, f"{v} ({v / len(df):.1%})", ha="center", va="bottom")
axes[0].set_title("Variable objectiu")
ha_pos = df.loc[df["ha_forestal"] > 0, "ha_forestal"]
axes[1].hist(np.log10(ha_pos), bins=50, color="#55a868")
axes[1].axvline(np.log10(LLINDAR_HA), color="red", ls="--", label=f"Llindar {LLINDAR_HA} ha")
axes[1].set_xlabel("log10(hectàrees forestals cremades)")
axes[1].set_title("Distribució de la superfície cremada")
axes[1].legend()
plt.tight_layout()
plt.savefig(FIGURES / "01_objectiu_i_hectarees.png", dpi=150)
plt.close()

# 2. Estacionalitat: quants incendis hi ha cada mes i quina part són grans
per_mes = df.groupby("mes")["incendi_gran"].agg(["size", "mean"])
fig, ax1 = plt.subplots(figsize=(10, 4.5))
ax1.bar(per_mes.index, per_mes["size"], color="#8da0cb", label="Nombre d'incendis")
ax1.set_xlabel("Mes")
ax1.set_ylabel("Nombre d'incendis")
ax2 = ax1.twinx()
ax2.plot(per_mes.index, 100 * per_mes["mean"], color="#c44e52", marker="o", label="% grans")
ax2.set_ylabel("% d'incendis grans")
ax2.grid(False)
ax1.set_xticks(range(1, 13))
fig.legend(loc="upper right", bbox_to_anchor=(0.9, 0.92))
plt.title("Estacionalitat dels incendis")
plt.tight_layout()
plt.savefig(FIGURES / "02_estacionalitat.png", dpi=150)
plt.close()

# 3. Evolució anual i separació train/test
per_any = df.groupby("any")["incendi_gran"].agg(["size", "mean"])
fig, ax1 = plt.subplots(figsize=(10, 4.5))
colors = ["#8da0cb" if a <= ANY_FI_TRAIN else "#fc8d62" for a in per_any.index]
ax1.bar(per_any.index, per_any["size"], color=colors)
ax1.set_ylabel("Nombre d'incendis (blau = train, taronja = test)")
ax2 = ax1.twinx()
ax2.plot(per_any.index, 100 * per_any["mean"], color="#c44e52", marker="o")
ax2.set_ylabel("% d'incendis grans")
ax2.grid(False)
plt.title("Incendis per any i separació temporal train/test")
plt.tight_layout()
plt.savefig(FIGURES / "03_per_any_split.png", dpi=150)
plt.close()

# 4. Variables meteorològiques segons l'objectiu
vars_meteo = {
    "hr_min": "Humitat mínima del dia (%)",
    "temp_max": "Temperatura màxima (°C)",
    "ratxa_max": "Ratxa màxima de vent (m/s)",
    "pluja_90d": "Pluja 90 dies abans (mm)",
    "balanc_hidric_30d": "Balanç hídric 30 dies (mm)",
    "ffmc_est": "FWI: humitat combustible fi (FFMC, estació)",
    "isi_est": "FWI: propagació inicial (ISI, estació)",
    "dc_est": "FWI: sequera profunda (DC, estació)",
    "log_densitat": "Densitat de població del municipi (log10)",
}
fig, axes = plt.subplots(3, 3, figsize=(15, 12))
for ax, (col, titol) in zip(axes.ravel(), vars_meteo.items()):
    sns.boxplot(data=df, x=df["incendi_gran"].map(ETIQ), y=col, ax=ax, showfliers=False,
                hue=df["incendi_gran"].map(ETIQ), palette=["#4c72b0", "#c44e52"], legend=False)
    ax.set_title(titol)
    ax.set_xlabel("")
    ax.set_ylabel("")
plt.suptitle("Meteorologia dels conats i dels incendis grans (sense outliers)")
plt.tight_layout()
plt.savefig(FIGURES / "04_meteo_vs_objectiu.png", dpi=150)
plt.close()

# 5. Correlacions entre variables d'entrada (redundàncies)
corr_cols = ["temp_max", "temp_mitjana", "hr_min", "hr_mitjana", "vent_mitja", "ratxa_max",
             "precipitacio", "pluja_7d", "pluja_30d", "pluja_90d", "dies_sense_pluja",
             "tmax_7d", "hrmin_7d", "balanc_hidric_30d", "et0", "incendis_comarca_7d",
             "ffmc", "dmc", "dc", "isi", "bui", "fwi", "temp_max_est", "hr_min_est", "vent_mitja_est",
             "altitud_municipi", "log_densitat", "lat", "lon", "incendi_gran"]
plt.figure(figsize=(16, 13))
sns.heatmap(df[corr_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0,
            annot_kws={"size": 7})
plt.title("Matriu de correlació")
plt.tight_layout()
plt.savefig(FIGURES / "05_correlacions.png", dpi=150)
plt.close()

# 6. "Regla del 30" dels bombers: T > 30 °C, HR < 30 % i vent > 30 km/h (8,3 m/s)
fig, ax = plt.subplots(figsize=(8, 6))
for clase, color, alpha in [(0, "#4c72b0", 0.25), (1, "#c44e52", 0.8)]:
    sub = df[df["incendi_gran"] == clase]
    ax.scatter(sub["temp_max"], sub["hr_min"], s=8, c=color, alpha=alpha, label=ETIQ[clase])
ax.axvline(30, color="k", ls="--")
ax.axhline(30, color="k", ls="--")
ax.text(31, 2, "T > 30 °C i HR < 30 %", fontsize=9)
ax.set_xlabel("Temperatura màxima (°C)")
ax.set_ylabel("Humitat relativa mínima (%)")
ax.set_title("Regla del 30: temperatura vs humitat")
ax.legend()
plt.tight_layout()
plt.savefig(FIGURES / "06_regla_del_30.png", dpi=150)
plt.close()

regla = (df["temp_max"] > 30) & (df["hr_min"] < 30) & (df["ratxa_max"] > 30 / 3.6)
print("\n=== Regla del 30 (T>30, HR<30, ratxa>30 km/h) ===")
print(pd.crosstab(regla.rename("regla_compleix"), df["incendi_gran"].map(ETIQ), margins=True))

# 7. Possibles biaixos: diferències entre comarques
per_comarca = (df.groupby("comarca")["incendi_gran"].agg(["size", "mean"])
               .sort_values("mean", ascending=False))
fig, ax = plt.subplots(figsize=(9, 10))
ax.barh(per_comarca.index, 100 * per_comarca["mean"], color="#c44e52")
for i, (n, m) in enumerate(zip(per_comarca["size"], per_comarca["mean"])):
    ax.text(100 * m + 0.3, i, f"n={n}", va="center", fontsize=7)
ax.invert_yaxis()
ax.set_xlabel("% d'incendis grans")
ax.set_title("Proporció d'incendis grans per comarca")
plt.tight_layout()
plt.savefig(FIGURES / "07_per_comarca.png", dpi=150)
plt.close()

print("\n=== Comarques amb pocs incendis (estimacions poc fiables) ===")
print(per_comarca[per_comarca["size"] < 50].round(3).to_string())
print("\nFigures guardades a", FIGURES)
