"""Check official non-representative daily observations at selected station/fire dates.

Run with internet: python src/check_weather_status.py PROJECT.csv OUTPUT.csv
This is a same-day check only; it does not trace impacts on previous-day windows or FWI.
"""
import sys
from pathlib import Path
import pandas as pd
import requests

url = 'https://analisi.transparenciacatalunya.cat/resource/7bvh-jvq2.json'
params = {'$select': 'codi_estacio,data_lectura,codi_variable,valor,estat',
          '$where': "data_lectura >= '2011-01-01' AND data_lectura < '2025-01-01' AND estat = 'No representatiu'",
          '$limit': 100000}
r = requests.get(url, params=params, timeout=180)
r.raise_for_status()
official = pd.DataFrame(r.json())
official['data'] = pd.to_datetime(official['data_lectura']).dt.normalize()
fires = pd.read_csv(sys.argv[1], parse_dates=['data'])
matches = fires[['id_incendi', 'data', 'codi_estacio']].merge(official, on=['data', 'codi_estacio'], how='inner')
print('Non-representative observations across all stations, variables and days:', len(official), flush=True)
print('Same-day matches at the selected station:', len(matches), 'affected fires:', matches.id_incendi.nunique(), flush=True)
print(matches[['id_incendi', 'data', 'codi_estacio', 'codi_variable', 'valor']].to_string(index=False), flush=True)
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
matches.to_csv(sys.argv[2], index=False)
