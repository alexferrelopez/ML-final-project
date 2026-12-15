# -*- coding: utf-8 -*-
"""Pas 1: descàrrega de les dades obertes.

Baixa cinc conjunts de dades del portal de Dades Obertes de Catalunya:
  1. Incendis forestals 2011-2024 (data, comarca, municipi i hectàrees cremades)
  2. Metadades de les estacions meteorològiques XEMA (comarca i coordenades de cada estació)
  3. Dades meteorològiques diàries de la XEMA (només les variables i anys que necessitem)
  4. Caps de municipi georeferenciats (latitud i longitud, per trobar l'estació més propera)
  5. Situació geogràfica dels ens locals (altitud, superfície i població de cada municipi)

La taula de la XEMA té més de 33 milions de files, així que la demanem per trossos
(una petició per variable i any) i en guardem només 3 columnes.
Si un fitxer ja existeix, no es torna a baixar.
"""

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests

from config import (DATA_RAW, ID_CAPS_MUNICIPI, ID_ENS_LOCALS, ID_EQUIPAMENTS, ID_ESTACIONS,
                    ID_INCENDIS, ID_XEMA_DIARIES, SOCRATA, XEMA_ANY_FI, XEMA_ANY_INICI, XEMA_VARIABLES)


def get_csv(url, params=None, retries=4):
    for intent in range(retries):
        try:
            r = requests.get(url, params=params, timeout=180)
            r.raise_for_status()
            return pd.read_csv(io.StringIO(r.content.decode("utf-8")), dtype=str)
        except Exception as e:
            if intent == retries - 1:
                raise
            print(f"  error ({e}), reintentant...")
            time.sleep(3 * (intent + 1))


def download_taula(id_dataset, fitxer, nom):
    """Baixa una taula sencera del portal (per a les taules petites)."""
    out = DATA_RAW / fitxer
    if out.exists():
        print(f"{nom}: ja descarregat")
        return
    df = get_csv(f"{SOCRATA}/api/views/{id_dataset}/rows.csv?accessType=DOWNLOAD")
    df.to_csv(out, index=False)
    print(f"{nom}: {len(df)} files")


def download_xema_tros(codi, any_):
    params = {
        "$select": "codi_estacio,data_lectura,valor",
        "$where": (f"codi_variable='{codi}' AND data_lectura >= '{any_}-01-01' "
                   f"AND data_lectura < '{any_ + 1}-01-01'"),
        "$limit": 1_000_000,
    }
    return get_csv(f"{SOCRATA}/resource/{ID_XEMA_DIARIES}.csv", params)


def download_xema():
    anys = range(XEMA_ANY_INICI, XEMA_ANY_FI + 1)
    for codi, nom in XEMA_VARIABLES.items():
        out = DATA_RAW / f"xema_{codi}_{nom}.parquet"
        if out.exists():
            print(f"XEMA {codi} {nom}: ja descarregat")
            continue
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(download_xema_tros, codi, a) for a in anys]
            trossos = [f.result() for f in as_completed(futures)]
        df = pd.concat(trossos, ignore_index=True)
        df["data_lectura"] = pd.to_datetime(df["data_lectura"]).dt.normalize()
        df["valor"] = pd.to_numeric(df["valor"], errors="coerce")
        df.to_parquet(out, index=False)
        print(f"XEMA {codi} {nom}: {len(df):,} files ({time.time() - t0:.0f} s)")


def download_parcs_bombers():
    """Baixa els Parcs de Bombers georeferenciats del catàleg d'Equipaments de Catalunya."""
    out = DATA_RAW / "parcs_bombers.csv"
    if out.exists():
        print("Parcs de Bombers: ja descarregat")
        return
    params = {
        "$select": "idequipament,nom,categoria,poblacio,codi_municipi,comarca,latitud,longitud",
        "$where": "upper(categoria) like '%PARCS DE BOMBERS%'",
        "$limit": 5000,
    }
    df = get_csv(f"{SOCRATA}/resource/{ID_EQUIPAMENTS}.csv", params)
    df.to_csv(out, index=False)
    print(f"Parcs de Bombers: {len(df)} files")


URL_EGIF = "https://raw.githubusercontent.com/RafaelRoq/incendios-es/main/incendios_pif.csv.gz"


def download_egif():
    """Baixa l'extracte EGIF (Partes de Incendio Forestal 1968-2023) necessari per a la v4."""
    out = DATA_RAW / "egif_pif_1968_2023.csv.gz"
    if out.exists():
        print("EGIF (1968-2023): ja descarregat")
        return
    for intent in range(4):
        try:
            with requests.get(URL_EGIF, stream=True, timeout=180) as r:
                r.raise_for_status()
                with out.open("wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            print(f"EGIF (1968-2023): {out.stat().st_size / (1024 * 1024):.1f} MB")
            return
        except Exception as e:
            if out.exists():
                out.unlink()
            if intent == 3:
                raise
            print(f"  error EGIF ({e}), reintentant...")
            time.sleep(3 * (intent + 1))


if __name__ == "__main__":
    download_taula(ID_INCENDIS, "incendis_2011_2024.csv", "Incendis")
    download_taula(ID_ESTACIONS, "estacions_xema.csv", "Estacions")
    download_taula(ID_CAPS_MUNICIPI, "municipis_coordenades.csv", "Coordenades dels municipis")
    download_taula(ID_ENS_LOCALS, "ens_locals.csv", "Altitud i població dels municipis")
    download_parcs_bombers()
    download_egif()
    download_xema()
    print("Descàrrega completa a", DATA_RAW)
