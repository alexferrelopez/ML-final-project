# Weather around fire detection

This branch evaluates historical weather available before detection. It does not
change the project app or deploy a model.

## Data and method

- Fire dates/times come from the research extract of official EGIF records, matched
  to the project fires by unique date, municipality and forest area. The matching
  uses the final outcome and therefore selects a retrospective subset. The 2022
  matches were checked against a saved official EGIF summary. Training-year matches
  were not independently verified.
- Detection timestamps are assumed to be local `Europe/Madrid` time. XEMA timestamps
  are in UTC. The EGIF timezone assumption and operational reporting delays need
  confirmation before use in a live system. Ambiguous/nonexistent daylight-saving
  timestamps are excluded.
- Station choice is the nearest station to the municipality centre within 25 km that
  station metadata says was active on the fire date. It is not necessarily the
  closest station to the ignition point. It is selected without same-day measurements.
- [Official XEMA measured data](https://analisi.transparenciacatalunya.cat/Medi-Ambient/Dades-meteorol-giques-de-la-XEMA/nzvn-apee/about_data)
  timestamps denote the **start** of a reading interval. For each variable the
  script only accepts a half-hourly or hourly interval that ended by detection and
  at most 90 minutes earlier. In this extraction the maximum selected age was 59 min.
  Historical XEMA records may already be validated; we cannot reconstruct when they
  became available to a real-time user. The extraction accepted all statuses made
  available by the source: 18,420 selected values were marked valid, 10 pending and
  190 had no status. These counts include readings for fires later excluded by the
  03:00 cutoff.
- Same-day full-day weather and same-day FWI are excluded from both pre-detection
  models. FWI is not used in those models because the existing FWI builder sometimes
  backward-fills missing values. Both receive the previous day's daily weather,
  earlier rain and water balance, and the same location/calendar features. The
  enhanced model adds recent temperature, humidity, wind and gusts. Original daily
  historical series may use county-average gap fills, as in the main project.
- Fires detected before 03:00 local time are excluded so the previous day's daily
  summary has ended even if the source day is interpreted in UTC. Missing readings
  are imputed within each training fold; this is a statistical fallback, not an
  implemented real-time service.

5,069 matched fires remained after the time-of-day cutoff, including 605 in 2022
and 72 large 2022 fires. Overall, recent temperature and humidity were available for
97.1% and wind/gusts for 81.9%. In 2022, the rates were 98.8% and 79.5%.

## Results

Each year from 2017 through 2022 is predicted with earlier years as training. The
2022 period has been examined before and is an exploratory evaluation. Thresholds
are chosen using training data to target 60% recall; actual future recall may differ.

| 2022 (605 matched fires, 72 large) | Average precision | Large fires caught | Alerts |
| --- | ---: | ---: | ---: |
| Earlier weather only | 0.260 | 47 | 233 |
| Earlier + latest completed weather | 0.269 | 41 | 181 |
| Original full-day model, retrospective reference | 0.244 | 46 | 187 |

The original full-day reference uses a different feature set and station-selection
method; it is not information that would necessarily be known at detection. It is
shown for context, not as a valid live model. The pre-detection comparison changes
the alert operating point as well as the ranking; it does not demonstrate a clear
improvement in missed fires. This subset and 72 positives limit generalization.

## Reproduce

Install the project's requirements. Obtain the project data, the matched-fire CSV
from `experiment/ignition-land-cover` and the EGIF extract, and run from this root:

```bash
python src/prepare_context.py MATCHED.csv EGIF.csv.gz CANDIDATES.csv STATIONS.csv data/processed/context.csv
python src/download_subdaily.py data/processed/context.csv data/raw/xema_subdaily data/processed/subdaily.parquet
python src/build_detection_data.py data/processed/context.csv data/processed/subdaily.parquet DAILY_STATION_DATA.parquet data/processed/detection_data.csv
python src/experiment_detection_weather.py data/processed/detection_data.csv
```

The download requires network access and caches batches; its optional final argument
limits requests for a pilot and should be omitted for the full experiment. The
selected reading timestamps and ages are saved under `data/processed` for auditing.
Aggregate results are in `models/experiment_detection_weather.csv`.
