"""Build comparable prior-day and detection-time weather features.

Run: python src/build_detection_data.py CONTEXT.csv SUBDAILY.parquet DAILY.parquet OUTPUT.csv
All readings must have completed by detection. Excludes local times before 03:00
to ensure yesterday's daily summaries have finished even if labelled in UTC.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

fires = pd.read_csv(sys.argv[1], parse_dates=['data', 'detection_utc', 'sh_start', 'ho_start', 'deteccion'])
observations = pd.read_parquet(sys.argv[2])
observations['start'] = pd.to_datetime(observations.data_lectura)
observations['value'] = pd.to_numeric(observations.valor_lectura, errors='coerce')
observations = observations[observations.value.notna() & observations.codi_base.isin(['SH', 'HO'])].copy()
observations['end'] = observations.start + pd.to_timedelta(observations.codi_base.map({'SH': 30, 'HO': 60}), unit='m')
observations = observations.rename(columns={'codi_estacio': 'weather_station'})
codes = {'32': 'live_temp', '33': 'live_humidity', '30': 'live_wind', '46': 'live_wind',
         '50': 'live_gust', '56': 'live_gust'}
observations['kind'] = observations.codi_variable.map(codes)
observations['priority'] = observations.codi_variable.map({'30': 0, '46': 1, '50': 0, '56': 1}).fillna(0)
keys = []
for col, minutes in [('sh_start', 30), ('ho_start', 60)]:
    for delta in (0, minutes):
        part = fires[['id_incendi', 'weather_station', 'detection_utc', col]].copy().rename(columns={col: 'start'})
        part['start'] -= pd.Timedelta(minutes=delta)
        keys.append(part)
keys = pd.concat(keys, ignore_index=True).drop_duplicates(['id_incendi', 'weather_station', 'start'])
joined = keys.merge(observations, on=['weather_station', 'start'], how='inner')
joined['age'] = (joined.detection_utc - joined.end).dt.total_seconds() / 60
joined = joined[joined.age.between(0, 90)].copy()
assert (joined.end <= joined.detection_utc).all()
joined = joined.sort_values(['id_incendi', 'kind', 'end', 'priority'], ascending=[True, True, False, True])
joined = joined.drop_duplicates(['id_incendi', 'kind'])
audit_path = Path(sys.argv[4]).parent / 'selected_subdaily_observations.csv'
audit_path.parent.mkdir(parents=True, exist_ok=True)
joined[['id_incendi', 'weather_station', 'kind', 'start', 'end', 'detection_utc', 'age', 'codi_base', 'codi_estat']].to_csv(audit_path, index=False)
print('Selected readings by interval:', joined.codi_base.value_counts().to_dict(), flush=True)
print('Maximum reading age in minutes:', joined.age.max(), flush=True)
wide = joined.pivot(index='id_incendi', columns='kind', values='value').reset_index()
fires = fires.merge(wide, on='id_incendi', how='left', validate='one_to_one')

# These station series are already gap-filled by the original builder. Only use
# previous days and rolling windows ending before the date of the fire. Exclude FWI:
# the original FWI preparation backward-fills some missing values from the future.
daily = pd.read_parquet(sys.argv[3])
daily = daily.rename(columns={'codi_estacio': 'weather_station'})
previous_cols = ['temp_max', 'hr_min', 'vent_mitja', 'ratxa_max', 'precipitacio']
historical_cols = ['pluja_7d', 'pluja_30d', 'pluja_90d', 'dies_sense_pluja', 'balanc_hidric_30d']
previous = daily[['weather_station', 'data'] + previous_cols].copy()
previous['data'] += pd.Timedelta(days=1)
previous = previous.rename(columns={c: 'previous_' + c for c in previous_cols})
history = daily[['weather_station', 'data'] + historical_cols].copy()
history = history.rename(columns={c: 'station_history_' + c for c in historical_cols})
fires = fires.merge(previous, on=['weather_station', 'data'], how='left', validate='many_to_one')
fires = fires.merge(history, on=['weather_station', 'data'], how='left', validate='many_to_one')
fires = fires[fires.deteccion.dt.hour >= 3].copy()
for col in ['live_temp', 'live_humidity', 'live_wind', 'live_gust']:
    if col not in fires:
        fires[col] = np.nan
print('Eligible after time-of-day safety cutoff:', len(fires), flush=True)
print('Available readings overall:', fires[['live_temp', 'live_humidity', 'live_wind', 'live_gust']].notna().mean().round(3).to_dict(), flush=True)
test = fires[fires['any'] == 2022]
print('2022 cases:', len(test), 'large fires:', int(test.incendi_gran.sum()), flush=True)
print('2022 reading coverage:', test[['live_temp', 'live_humidity', 'live_wind', 'live_gust']].notna().mean().round(3).to_dict(), flush=True)
Path(sys.argv[4]).parent.mkdir(parents=True, exist_ok=True)
fires.to_csv(sys.argv[4], index=False)
