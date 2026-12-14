# Vegetation around reported fire starting points

This exploratory experiment compares identical sets of fires with and without land
cover around matched EGIF starting points. It does not modify the main model or app.

## Sources and checks

- Fire locations are from a [third-party extract](https://github.com/RafaelRoq/incendios-es)
  of the official EGIF reports. The project fire data has no report number, so
  matching uses date, municipality, and forest area and requires unique keys on both
  sides. This is not a guaranteed identity match and preferentially excludes some
  types of fires.
- We independently checked all 617 matched 2022 report numbers against a saved copy
  of the official EGIF summary export, obtained from [this research repository](https://github.com/JaimeOnaindia/incendios-forestales-espana).
  All 617 matched on date and coordinates and on area to within the 0.01 ha rounding
  of the project data. All 617 had datum ETRS89 in that export. This does not
  independently verify the 2011–2021 matches.
- The [ICGC 2009 land-cover map](https://www.icgc.cat/ca/Geoinformacio-i-mapes/Mapes/Mapa-de-cobertes-del-sol-de-Catalunya)
  is sampled at approximately 64 m and summarized within 500 m of the coordinates.
  Its simplified map was created in 2019; the 2017–2018 comparisons are retrospective.
  For older EGIF locations with missing datum, this analysis assumes ETRS89 without
  verifying that assumption.
- Nine fires with fewer than 100 valid map pixels in the area were excluded for
  both models. Models use identical remaining records and the same original features;
  the enhanced model adds six land-cover shares.

## Interpretation

On this data-quality branch the saved `models/experiment_ignition_cover.csv` uses
the additional candidate matches documented in `DATA_QUALITY_EXPERIMENT.md`.
The 2022 evaluation cases are unchanged; earlier-year evaluation sets include new
candidates and are not directly comparable to the prior branch's earlier years.

The 2022 comparison covers 617 of 643 fires and 74 of 76 fires that reached 1 ha.
This matched subset is not representative of the whole data set. In particular,
matching by burned area and requiring a unique match can change which fires remain.
The 2022 period was previously inspected, so it is exploratory, and 74 large
fires still make results uncertain. Results do not establish improvement in deployment.
Reported thresholds target 60% recall on earlier training folds, without guaranteeing
that recall in a future year.

## Reproduce

Install project requirements plus geopandas, rasterio, and openpyxl. Obtain the
EGIF extract, the saved official 2022 export, and the original processed dataset.
From the root of this worktree:

```bash
python src/prepare_matches.py PROJECT.csv EGIF.csv.gz data/processed/matched.csv
python src/verify_official_export.py data/processed/matched.csv EGIF_2022.xlsx data/processed/verified_2022.csv
python src/ignition_cover.py data/processed/matched.csv data/processed/ignition_cover.csv
python src/experiment_ignition_cover.py data/processed/matched.csv data/processed/ignition_cover.csv
python src/experiment_fallback.py PROJECT.csv data/processed/matched.csv data/processed/ignition_cover.csv
```

The official land-cover raster is read over the internet and is not downloaded in
full. Results are saved in `models/experiment_ignition_cover.csv`.

## Correction and fallback

The original match calculation incorrectly subtracted agricultural and other areas
from an EGIF field that already represented non-arboreal forest. It has been fixed:
forest area is the sum of arboreal and non-arboreal forest. This raised the 2022
matched large-fire count from 28 to 74 and supersedes the earlier conclusions.

`experiment_fallback.py` tries a baseline model trained on all 2011–2021 fires when
a matched starting-point cover is unavailable, and a model trained on matched fires
otherwise. It compares binary alerts on all 643 fires from 2022. Availability in
this retrospective test depends on matching using the known final burned area, so
it does not recreate real alert-time availability. It does not calibrate or combine
probabilities and does not implement a production fallback.
