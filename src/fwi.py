# -*- coding: utf-8 -*-
"""Índex meteorològic d'incendis canadenc (Fire Weather Index, FWI; Van Wagner 1987).

És l'índex de risc que fan servir l'EFFIS (Copernicus) i molts serveis forestals europeus.
Es calcula dia a dia i té memòria: cada codi depèn del seu valor del dia anterior.
  - FFMC: humitat del combustible fi (fullaraca), reacciona en hores.
  - DMC: humitat de la capa d'humus poc compactada, reacciona en setmanes.
  - DC: sequera profunda del sòl, reacciona en mesos.
  - ISI (propagació inicial) = FFMC + vent.  BUI (combustible disponible) = DMC + DC.
  - FWI = ISI + BUI: intensitat potencial del foc.

Aproximació amb dades DIÀRIES: l'índex original fa servir la temperatura, la humitat i el vent
de les 12 h solars i la pluja de les 24 h anteriors. Aquí fem servir la temperatura màxima, la
humitat mínima, el vent mitjà del dia i la pluja del dia, que són els valors més propers a les
condicions de migdia. Els factors de durada del dia són els de la taula original (latitud ~46° N).
El càlcul és continu tot l'any (com fa l'EFFIS), sense reiniciar els codis a l'hivern.

Els codis del dia d fan servir només la meteorologia fins al dia d (la mateixa informació que
la resta de variables "del dia"), mai dies posteriors.
"""

import numpy as np

# Factors de durada del dia per mes (DMC) i d'evapotranspiració (DC), ajustats per a latitud
# mediterrània (~41.5° N, Catalunya; Lawson & Armitage 2008 / Van Wagner 1987).
# A l'hivern i primavera els dies són més llargs que al Canadà (46° N), capturant millor
# l'assecament del combustible en incendis de febrer-març.
LE_DMC = np.array([7.9, 8.4, 9.4, 12.3, 13.4, 13.6, 12.2, 10.9, 9.6, 8.5, 7.7, 7.0])
LF_DC = np.array([-1.0, -1.0, -0.5, 1.2, 3.8, 5.6, 6.2, 5.0, 2.6, 0.8, -0.8, -1.0])

# Valors inicials estàndard
FFMC0, DMC0, DC0 = 85.0, 6.0, 15.0


def ffmc_dia(ffmc0, T, H, W, r):
    mo = 147.2 * (101 - ffmc0) / (59.5 + ffmc0)
    rf = np.where(r > 0.5, r - 0.5, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        mojat = mo + 42.5 * rf * np.exp(-100 / (251 - mo)) * (1 - np.exp(-6.93 / rf))
        mojat = np.where(mo > 150, mojat + 0.0015 * (mo - 150) ** 2 * np.sqrt(rf), mojat)
    mo = np.where(r > 0.5, np.minimum(mojat, 250), mo)

    ed = 0.942 * H ** 0.679 + 11 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    ew = 0.618 * H ** 0.753 + 10 * np.exp((H - 100) / 10) + 0.18 * (21.1 - T) * (1 - np.exp(-0.115 * H))
    # Assecat (el combustible és més humit que l'equilibri)
    ko = 0.424 * (1 - (H / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - (H / 100) ** 8)
    m_sec = ed + (mo - ed) * 10 ** (-ko * 0.581 * np.exp(0.0365 * T))
    # Humectació (el combustible és més sec que l'equilibri)
    k1 = 0.424 * (1 - ((100 - H) / 100) ** 1.7) + 0.0694 * np.sqrt(W) * (1 - ((100 - H) / 100) ** 8)
    m_hum = ew - (ew - mo) * 10 ** (-k1 * 0.581 * np.exp(0.0365 * T))
    m = np.where(mo > ed, m_sec, np.where(mo < ew, m_hum, mo))
    return np.clip(59.5 * (250 - m) / (147.2 + m), 0, 101)


def dmc_dia(dmc0, T, H, r, mes):
    T = np.maximum(T, -1.1)
    rk = 1.894 * (T + 1.1) * (100 - H) * LE_DMC[mes - 1] * 1e-4
    re = 0.92 * r - 1.27
    with np.errstate(invalid="ignore", divide="ignore"):
        mo = 20 + np.exp(5.6348 - dmc0 / 43.43)
        b = np.where(dmc0 <= 33, 100 / (0.5 + 0.3 * dmc0),
                     np.where(dmc0 <= 65, 14 - 1.3 * np.log(dmc0), 6.2 * np.log(dmc0) - 17.2))
        mr = mo + 1000 * re / (48.77 + b * re)
        pr = np.maximum(244.72 - 43.43 * np.log(mr - 20), 0)
    p0 = np.where(r > 1.5, pr, dmc0)
    return np.maximum(p0 + rk, 0)


def dc_dia(dc0, T, r, mes):
    T = np.maximum(T, -2.8)
    pe = np.maximum((0.36 * (T + 2.8) + LF_DC[mes - 1]) / 2, 0)
    rd = 0.83 * r - 1.27
    with np.errstate(invalid="ignore", divide="ignore"):
        qr = 800 * np.exp(-dc0 / 400) + 3.937 * rd
        dr = np.maximum(400 * np.log(800 / qr), 0)
    d0 = np.where(r > 2.8, dr, dc0)
    return d0 + pe


def isi(ffmc, W):
    m = 147.2 * (101 - ffmc) / (59.5 + ffmc)
    ff = 91.9 * np.exp(-0.1386 * m) * (1 + m ** 5.31 / 4.93e7)
    return 0.208 * np.exp(0.05039 * W) * ff


def bui(dmc, dc):
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.where(dmc <= 0.4 * dc, 0.8 * dmc * dc / (dmc + 0.4 * dc),
                     dmc - (1 - 0.8 * dc / (dmc + 0.4 * dc)) * (0.92 + (0.0114 * dmc) ** 1.7))
    return np.nan_to_num(np.maximum(u, 0))


def fwi(isi_, bui_):
    fd = np.where(bui_ <= 80, 0.626 * bui_ ** 0.809 + 2, 1000 / (25 + 108.64 * np.exp(-0.023 * bui_)))
    b = 0.1 * isi_ * fd
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.exp(2.72 * (0.434 * np.log(b)) ** 0.647)
    return np.where(b > 1, s, b)


def calcular_fwi(temp, hr, vent_kmh, pluja, mesos):
    """Calcula el sistema FWI per a moltes sèries alhora.

    temp, hr, vent_kmh, pluja: matrius (dies x sèries), sense valors que falten.
    mesos: vector amb el mes (1-12) de cada dia.
    Retorna un diccionari amb una matriu (dies x sèries) per a cada codi.
    """
    n_dies, n_series = temp.shape
    hr = np.clip(hr, 0, 100)
    vent_kmh = np.maximum(vent_kmh, 0)
    pluja = np.maximum(pluja, 0)
    out = {k: np.empty((n_dies, n_series)) for k in ["ffmc", "dmc", "dc", "isi", "bui", "fwi"]}
    f0 = np.full(n_series, FFMC0)
    p0 = np.full(n_series, DMC0)
    d0 = np.full(n_series, DC0)
    for t in range(n_dies):
        T, H, W, r, mes = temp[t], hr[t], vent_kmh[t], pluja[t], mesos[t]
        f0 = ffmc_dia(f0, T, H, W, r)
        p0 = dmc_dia(p0, T, H, r, mes)
        d0 = dc_dia(d0, T, r, mes)
        out["ffmc"][t], out["dmc"][t], out["dc"][t] = f0, p0, d0
    out["isi"] = isi(out["ffmc"], vent_kmh)
    out["bui"] = bui(out["dmc"], out["dc"])
    out["fwi"] = fwi(out["isi"], out["bui"])
    return out
