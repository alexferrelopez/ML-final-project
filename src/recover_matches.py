"""Find additional unambiguous date/municipality/forest-area matches.

Run: python src/recover_matches.py PROJECT.csv EGIF.csv.gz EXISTING.csv OUTPUT.csv
Matching final area is retrospective; candidate matches are not verified identities.
"""
import sys
from pathlib import Path
import pandas as pd

p = pd.read_csv(sys.argv[1])
e = pd.read_csv(sys.argv[2], sep=';', low_memory=False)
existing = pd.read_csv(sys.argv[3])
p = p[p['any'].between(2011, 2022)].copy()
e = e[e['anio'].between(2011, 2022) & (e.idcomunidad == 2)].copy()
p['mun_key'] = (p.codi_municipi // 10).astype(int)
e['mun_key'] = (e.idprovincia * 1000 + e.idmunicipio).astype(int)
p['date_key'] = pd.to_datetime(p.data).dt.strftime('%Y-%m-%d')
e['date_key'] = pd.to_datetime(e.deteccion, errors='coerce').dt.strftime('%Y-%m-%d')
e['forest_area'] = e.superficiearboladatotal + e.superficienoarboladatotal
e = e[['mun_key', 'date_key', 'forest_area', 'numeroparte', 'huso', 'x', 'y', 'iddatum']]
options = p.merge(e, on=['mun_key', 'date_key'], how='inner')
options['area_diff'] = (options.ha_forestal - options.forest_area).abs()
options = options[options.area_diff <= .0200001].copy()
options['n_project'] = options.groupby('id_incendi')['numeroparte'].transform('size')
options['n_egif'] = options.groupby('numeroparte')['id_incendi'].transform('size')
unique = options[(options.n_project == 1) & (options.n_egif == 1)].copy()
unique = unique[~unique.id_incendi.isin(existing.id_incendi) & ~unique.numeroparte.isin(existing.numeroparte)]
unique = unique[(unique.huso == 31) & unique.x.between(250000, 550000) & unique.y.between(4450000, 4800000)]
assert unique.id_incendi.is_unique and unique.numeroparte.is_unique
Path(sys.argv[4]).parent.mkdir(parents=True, exist_ok=True)
unique.to_csv(sys.argv[4], index=False)
print('Additional one-to-one candidates within 0.02 ha:', len(unique), flush=True)
print(unique.groupby('any').agg(fires=('id_incendi', 'size'), large=('incendi_gran', 'sum')).to_string(), flush=True)
print('Maximum forest-area difference:', unique.area_diff.max(), flush=True)
