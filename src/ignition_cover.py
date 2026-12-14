"""Summarize official 2009 land cover within 500 m of candidate ignition points.

Run with internet: python src/ignition_cover.py MATCHED.csv OUTPUT.csv
The raster is sampled using its approximately 64 m overview. Datum is missing for
some historic coordinates; 2022 coordinates are verified against the EGIF export.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from affine import Affine
from rasterio.enums import Resampling
from rasterio.transform import rowcol, xy

URL = 'https://datacloud.icgc.cat/datacloud/cobertes-sol/tif_unzip/cobertes-sol-v1r0-2009.tif'
groups = {'local_dense_forest': [7, 8, 9], 'local_open_forest': [11, 12, 13, 15],
          'local_shrub': [10], 'local_grass': [14], 'local_agriculture': list(range(1, 7)),
          'local_urban': list(range(21, 36))}
fires = pd.read_csv(sys.argv[1])
with rasterio.open(URL) as src:
    height, width = round(src.height / 64), round(src.width / 64)
    cover = src.read(1, out_shape=(height, width), resampling=Resampling.nearest)
    transform = src.transform * Affine.scale(src.width / width, src.height / height)
    print('Map sampled:', cover.shape, flush=True)

rows = []
for fire in fires.itertuples(index=False):
    r, c = rowcol(transform, fire.x, fire.y)
    radius_cells = 9
    r0, r1 = max(0, r - radius_cells), min(height, r + radius_cells + 1)
    c0, c1 = max(0, c - radius_cells), min(width, c + radius_cells + 1)
    if r0 >= r1 or c0 >= c1:
        rows.append({'id_incendi': fire.id_incendi, 'cover_pixels': 0})
        continue
    rr, cc = np.mgrid[r0:r1, c0:c1]
    xs = transform.c + (cc + .5) * transform.a
    ys = transform.f + (rr + .5) * transform.e
    circle = ((xs - fire.x) ** 2 + (ys - fire.y) ** 2) <= 500 ** 2
    vals = cover[r0:r1, c0:c1][circle]
    vals = vals[(vals >= 1) & (vals <= 41)]
    row = {'id_incendi': fire.id_incendi, 'cover_pixels': len(vals)}
    for name, classes in groups.items():
        row[name] = np.isin(vals, classes).mean() if len(vals) else np.nan
    rows.append(row)
out = pd.DataFrame(rows)
Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True)
out.to_csv(sys.argv[2], index=False)
print('Saved:', len(out), 'rows; no valid cover:', (out.cover_pixels == 0).sum(),
      'fewer than 100 valid pixels:', (out.cover_pixels < 100).sum(), flush=True)
