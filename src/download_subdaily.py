"""Download only station/interval observations needed for fire detections.

Run with internet: python src/download_subdaily.py CONTEXT.csv CACHE_DIR OUTPUT.parquet [MAX_REQUESTS]
Requests are cached by content and resumed on reruns. This is a research extraction.
"""
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import pandas as pd
import requests

url = 'https://analisi.transparenciacatalunya.cat/resource/nzvn-apee.json'
df = pd.read_csv(sys.argv[1], parse_dates=['sh_start', 'ho_start'])
cache = Path(sys.argv[2])
cache.mkdir(parents=True, exist_ok=True)
out = Path(sys.argv[3])
times = []
for col, minutes in [('sh_start', 30), ('ho_start', 60)]:
    for delta in (0, minutes):
        part = df[['weather_station', col]].copy().rename(columns={col: 'start'})
        part['start'] -= pd.Timedelta(minutes=delta)
        times.append(part)
times = pd.concat(times, ignore_index=True).dropna().drop_duplicates()
tasks = []
for station, group in times.groupby('weather_station'):
    starts = sorted(group.start.dt.strftime('%Y-%m-%dT%H:%M:%S').unique())
    for i in range(0, len(starts), 70):
        chunk = starts[i:i + 70]
        ident = hashlib.sha256((station + '|' + '|'.join(chunk)).encode()).hexdigest()
        tasks.append((station, chunk, cache / f'{ident}.json'))
if len(sys.argv) > 4:
    tasks = tasks[:int(sys.argv[4])]
print('Stations:', times.weather_station.nunique(), 'unique station/intervals:', len(times), 'requests:', len(tasks), flush=True)


def get(task):
    station, starts, filename = task
    if filename.exists():
        return filename
    literals = ','.join("'" + t + "'" for t in starts)
    where = (f"codi_estacio='{station}' AND data_lectura in ({literals}) AND "
             "codi_variable in ('30','32','33','46','50','56') AND codi_base in ('SH','HO')")
    for attempt in range(4):
        try:
            r = requests.get(url, params={'$select': 'codi_estacio,codi_variable,data_lectura,valor_lectura,codi_estat,codi_base',
                                          '$where': where, '$limit': 5000}, timeout=120)
            r.raise_for_status()
            records = r.json()
            if len(records) >= 5000:
                raise ValueError('Response may be truncated')
            filename.write_text(json.dumps(records), encoding='utf-8')
            return filename
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


with ThreadPoolExecutor(max_workers=6) as pool:
    pending = [pool.submit(get, task) for task in tasks]
    for i, future in enumerate(as_completed(pending), 1):
        future.result()
        if i % 25 == 0 or i == len(tasks):
            print('Completed requests:', i, '/', len(tasks), flush=True)
records = []
for _, _, filename in tasks:
    records.extend(json.loads(filename.read_text(encoding='utf-8')))
out.parent.mkdir(parents=True, exist_ok=True)
pd.DataFrame(records).to_parquet(out, index=False)
print('Saved observations:', len(records), 'to', out, flush=True)
