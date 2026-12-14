"""Compare candidate 2022 matches against a saved EGIF official summary export.

Run: python src/verify_official_export.py MATCHED.csv EGIF_2022.xlsx OUTPUT.csv
The workbook is an independently published copy of the official EGIF export.
"""
import sys
from pathlib import Path
import pandas as pd

matched = pd.read_csv(sys.argv[1])
matched = matched[matched['any'] == 2022].copy()
official = pd.read_excel(sys.argv[2], dtype=str)
official['numeroparte'] = pd.to_numeric(official['NumeroParte'], errors='coerce')
official['official_date'] = pd.to_datetime(official['Detectado'], dayfirst=True, errors='coerce').dt.strftime('%Y-%m-%d')
official['official_x'] = pd.to_numeric(official['CoordenadaX'], errors='coerce')
official['official_y'] = pd.to_numeric(official['CoordenadaY'], errors='coerce')
official['official_area'] = pd.to_numeric(official['SuperficieTotalForestal'].str.replace(',', '.', regex=False), errors='coerce')
out = matched.merge(official[['numeroparte', 'official_date', 'official_x', 'official_y', 'official_area', 'Municipio', 'Datum']],
                    on='numeroparte', how='left', validate='one_to_one')
out['verified'] = ((out.data == out.official_date) & (out.x == out.official_x) & (out.y == out.official_y)
                   & ((out.ha_forestal - out.official_area).abs() <= .0050001))
Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
out[['numeroparte', 'data', 'municipi', 'ha_forestal', 'x', 'y', 'Municipio', 'Datum', 'verified']].to_csv(sys.argv[3], index=False)
print('2022 matches checked:', len(out), 'found in official export:', out.official_date.notna().sum(),
      'matching date, forest area and coordinates:', out.verified.sum())
print(out.loc[~out.verified, ['numeroparte', 'data', 'official_date', 'ha_forestal', 'official_area', 'x', 'official_x', 'y', 'official_y']].head(10).to_string(index=False))
