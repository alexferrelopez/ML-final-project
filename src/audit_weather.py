"""Check which selected-station readings actually existed before gap filling.

Run: python src/audit_weather.py PROJECT.csv RAW_DIRECTORY OUTPUT.csv
The download retained values but not Meteocat's validation/status flags.
"""
import sys
from pathlib import Path
import pandas as pd

fires = pd.read_csv(sys.argv[1], parse_dates=['data'])
root = Path(sys.argv[2])
checks = {
    'station_rain_missing': ['xema_1300_precipitacio.parquet'],
    'station_wind_missing': ['xema_1503_vent_mitja_10m.parquet', 'xema_1505_vent_mitja_2m.parquet'],
    'station_gust_missing': ['xema_1512_ratxa_max_10m.parquet', 'xema_1514_ratxa_max_2m.parquet'],
    'station_et0_missing': ['xema_1700_et0.parquet'],
}
keys = fires[['id_incendi', 'data', 'codi_estacio', 'incendi_gran']].copy()
for name, files in checks.items():
    frames = []
    for file in files:
        data = pd.read_parquet(root / file, columns=['codi_estacio', 'data_lectura', 'valor'])
        data = data[data.valor.notna()][['codi_estacio', 'data_lectura']]
        frames.append(data.rename(columns={'data_lectura': 'data'}))
    observed = pd.concat(frames, ignore_index=True).drop_duplicates()
    observed['observed'] = True
    keys = keys.merge(observed, on=['data', 'codi_estacio'], how='left', validate='many_to_one')
    keys[name] = keys.pop('observed').notna().astype(int)
    keys[name] = 1 - keys[name]
    print(name, 'missing:', int(keys[name].sum()), 'of', len(keys), flush=True)
    print('  missing rate by year:', keys.groupby(keys.data.dt.year)[name].mean().round(3).to_dict(), flush=True)
out = keys[['id_incendi'] + list(checks)]
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(sys.argv[3], index=False)
print('Saved:', sys.argv[3], flush=True)
