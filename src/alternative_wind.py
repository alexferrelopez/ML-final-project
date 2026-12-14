"""Use the closest station with an actual wind/gust measurement for missing values.

Run: python src/alternative_wind.py PROJECT.csv CANDIDATES.csv RAW_DIR FLAGS.csv OUTPUT.csv
Keeps the existing daily FWI unchanged; this is a targeted experiment, not a rebuilt FWI.
"""
import sys
from pathlib import Path
import pandas as pd

fires = pd.read_csv(sys.argv[1], parse_dates=['data'])
candidates = pd.read_csv(sys.argv[2])
root = Path(sys.argv[3])
flags = pd.read_csv(sys.argv[4])
fires = fires.merge(flags, on='id_incendi', validate='one_to_one')
output = fires[['id_incendi', 'vent_mitja_est', 'ratxa_max_est']].copy().set_index('id_incendi')
for missing_flag, target, files in [
    ('station_wind_missing', 'vent_mitja_est', ['xema_1503_vent_mitja_10m.parquet', 'xema_1505_vent_mitja_2m.parquet']),
    ('station_gust_missing', 'ratxa_max_est', ['xema_1512_ratxa_max_10m.parquet', 'xema_1514_ratxa_max_2m.parquet']),
]:
    measured = []
    for priority, filename in enumerate(files):
        raw = pd.read_parquet(root / filename, columns=['codi_estacio', 'data_lectura', 'valor'])
        raw = raw[raw.valor.notna()].rename(columns={'data_lectura': 'data'})
        raw['priority'] = priority
        measured.append(raw)
    data = pd.concat(measured, ignore_index=True).groupby(['codi_estacio', 'data', 'priority'], as_index=False)['valor'].mean()
    data = data.sort_values('priority').drop_duplicates(['codi_estacio', 'data'])
    need = fires[fires[missing_flag] == 1][['id_incendi', 'codi_municipi', 'data']]
    options = need.merge(candidates, on='codi_municipi').merge(data, on=['codi_estacio', 'data'])
    options = options.sort_values(['id_incendi', 'dist_estacio_km', 'codi_estacio']).drop_duplicates('id_incendi')
    output.loc[options.id_incendi, target] = options.set_index('id_incendi')['valor']
    print(target, 'missing at original station:', len(need), 'alternative found:', len(options),
          'median distance km:', round(options.dist_estacio_km.median(), 1), flush=True)
out = output.reset_index()
Path(sys.argv[5]).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(sys.argv[5], index=False)
