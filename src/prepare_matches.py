"""Prepare unambiguous candidate matches and list report IDs for manual verification.

Run: python src/prepare_matches.py PROJECT.csv EGIF.csv.gz OUTPUT.csv
"""
import sys
from pathlib import Path
import pandas as pd

p = pd.read_csv(sys.argv[1])
e = pd.read_csv(sys.argv[2], sep=';', low_memory=False)
p = p[p['any'].between(2011, 2022)].copy()
e = e[e['anio'].between(2011, 2022) & (e['idcomunidad'] == 2)].copy()
p['municipality_key'] = (p['codi_municipi'] // 10).astype(int)
e['municipality_key'] = (e['idprovincia'] * 1000 + e['idmunicipio']).astype(int)
p['date_key'] = pd.to_datetime(p['data']).dt.strftime('%Y-%m-%d')
e['date_key'] = pd.to_datetime(e['deteccion'], errors='coerce').dt.strftime('%Y-%m-%d')
p['area_key'] = (p['ha_forestal'] * 100).round().astype('Int64')
f = (e['superficiearboladatotal'].fillna(0) + e['superficienoarboladatotal'].fillna(0)
     - e['superficienoarboladaagricola'].fillna(0) - e['superficienoarboladaotras'].fillna(0))
e['area_key'] = (f * 100).round().astype('Int64')
keys = ['date_key', 'municipality_key', 'area_key']
p['key_count'] = p.groupby(keys, dropna=False)['municipality_key'].transform('size')
e['key_count'] = e.groupby(keys, dropna=False)['municipality_key'].transform('size')
e = e[keys + ['key_count', 'numeroparte', 'huso', 'x', 'y', 'iddatum']]
out = p[p.key_count == 1].merge(e[e.key_count == 1], on=keys, suffixes=('', '_egif'), validate='one_to_one')
out = out[(out.huso == 31) & out.x.between(250000, 550000) & out.y.between(4450000, 4800000)].copy()
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(sys.argv[3], index=False)
print('Matches:', len(out))
print(out[out['any'] == 2022][['numeroparte', 'data', 'municipi', 'ha_forestal', 'x', 'y', 'iddatum']].head(6).to_string(index=False))
