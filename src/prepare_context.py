"""Prepare dated fire/station context without using same-day weather to pick a station.

Run: python src/prepare_context.py MATCHED.csv EGIF.csv.gz CANDIDATES.csv STATIONS.csv OUTPUT.csv
The fire-report timezone is assumed to be Europe/Madrid; confirm with EGIF before use.
"""
import sys
from pathlib import Path
import pandas as pd

fires = pd.read_csv(sys.argv[1], parse_dates=['data'])
egif = pd.read_csv(sys.argv[2], sep=';', usecols=['numeroparte', 'deteccion'])
candidates = pd.read_csv(sys.argv[3])
stations = pd.read_csv(sys.argv[4], dtype=str)
stations['start'] = pd.to_datetime(stations.DATA_ALTA, dayfirst=True, errors='coerce')
stations['end'] = pd.to_datetime(stations.DATA_BAIXA, dayfirst=True, errors='coerce')
fires = fires.merge(egif, on='numeroparte', validate='one_to_one')
dt = pd.to_datetime(fires.deteccion, errors='coerce')
fires['detection_utc'] = (dt.dt.tz_localize('Europe/Madrid', ambiguous='NaT', nonexistent='NaT')
                          .dt.tz_convert('UTC').dt.tz_localize(None))
fires['date_consistent'] = dt.dt.normalize().eq(fires.data.dt.normalize())
options = (fires[['id_incendi', 'codi_municipi', 'data']].merge(candidates, on='codi_municipi')
           .merge(stations[['CODI_ESTACIO', 'start', 'end']], left_on='codi_estacio', right_on='CODI_ESTACIO'))
options = options[(options.start.notna()) & (options.start <= options.data) &
                  (options.end.isna() | (options.end >= options.data))]
options = options.sort_values(['id_incendi', 'dist_estacio_km', 'codi_estacio']).drop_duplicates('id_incendi')
options = options.rename(columns={'codi_estacio': 'weather_station', 'dist_estacio_km': 'weather_distance'})
fires = fires.merge(options[['id_incendi', 'weather_station', 'weather_distance']], on='id_incendi', how='left', validate='one_to_one')
fires = fires[fires.detection_utc.notna() & fires.date_consistent].copy()
utc = fires.detection_utc
# The official timestamp marks the beginning of each 30-minute or one-hour interval.
fires['sh_start'] = (utc - pd.Timedelta(minutes=30)).dt.floor('30min')
fires['ho_start'] = (utc - pd.Timedelta(hours=1)).dt.floor('h')
Path(sys.argv[5]).parent.mkdir(parents=True, exist_ok=True)
fires.to_csv(sys.argv[5], index=False)
print('Eligible fires:', len(fires), 'with active station:', fires.weather_station.notna().sum(), flush=True)
print(fires.groupby('any').agg(fires=('id_incendi', 'size'), large=('incendi_gran', 'sum'),
                                with_station=('weather_station', 'count')).to_string(), flush=True)
