# Data-quality investigation

This branch explores the existing project data; it does not change the main model,
the app, or the source data. The 2022–2024 and 2022 test periods were previously
inspected, so results are exploratory.

## Location matching

`recover_matches.py` checks project/EGIF cases not already matched using date,
municipality and forest area. It accepts a forest-area difference up to 0.02 ha only
if the candidate pairing is unique among **all** records on both sides, has a
plausible zone-31 coordinate, and neither record is already matched. This identified
992 additional **candidate** matches through 2021, four of which are 1 ha or more.
Most have a 0.01 ha discrepancy and 856 project records have zero recorded forest
area. They are plausible, not verified identities; do not overwrite the original data.

Adding these candidates to the existing matched-fire training set leaves the 2022
evaluation cases unchanged. For the current model with local vegetation, the score
changed from 0.278 to 0.281, with 45 large fires caught in both runs and alerts
falling from 187 to 176. This is a small, exploratory result; the extra candidates
have not been individually verified and matching depends on the final outcome.
Earlier-year evaluation populations change when candidates are added and should not
be directly compared across runs.

## Weather coverage

The original selected station had no wind observation for 1,231 of 7,545 fires and
no gust observation for 1,221. The existing builder fills those gaps with regional
averages. An actual alternative station within 25 km was found for all such cases;
its median distance from the municipality centre was 9.3 km. The `alternative_wind`
experiment substitutes its observed daily wind or gust, but does **not** rebuild the
FWI or its history; do not treat it as a complete replacement pipeline.

The original download retains the observation value but discards the official XEMA
`estat` quality label. Current official data for 2011–2024 reported 70 daily records
labelled `No representatiu` across all stations and variables; none matched the
selected station and date of a project fire. This checks same-day records only: it
does not exclude indirect effects through other stations, historical windows or FWI.
The data was queried from the official source at the time of this investigation.

As a targeted model comparison, `experiment_weather_quality.py` tests the existing
regional substitution, nearby observations, indicators for missing station wind,
gust and evapotranspiration, and their combination. On 2022–2024, the original
model scored 0.285 and caught 110 large fires with 477 alerts; the combined variant
scored 0.288 and caught 111 with 477 alerts. Earlier-year differences were also
small. These results do not demonstrate a reliable improvement and thresholds can
change the caught/alert counts.

We found no temperature outside -30 to 50 C, humidity outside 0–100%, or negative
daily rain/wind in the project inputs. Such checks do not prove readings are correct.
The 100 apparent duplicate fire records remain in place; we cannot establish that
they are duplicates of the same event.

## Reproduce

Install project requirements plus geopandas, rasterio, and openpyxl. Have the original
processed project data, raw XEMA files, the EGIF extract, and the original matched
fire and cover files from `experiment/ignition-land-cover` available.

```bash
python src/audit_weather.py PROJECT.csv RAW_DIR FLAGS.csv
python src/alternative_wind.py PROJECT.csv CANDIDATES.csv RAW_DIR FLAGS.csv ALTERNATIVES.csv
python src/experiment_weather_quality.py PROJECT.csv FLAGS.csv ALTERNATIVES.csv
python src/inspect_weather_schema.py
python src/check_weather_status.py PROJECT.csv STATUS_MATCHES.csv
python src/recover_matches.py PROJECT.csv EGIF.csv.gz OLD_MATCHES.csv NEW_MATCHES.csv
python src/ignition_cover.py NEW_MATCHES.csv NEW_COVER.csv
python src/combine_candidates.py OLD_MATCHES.csv NEW_MATCHES.csv OLD_COVER.csv NEW_COVER.csv OUTPUT_DIR
python src/experiment_ignition_cover.py OUTPUT_DIR/combined_matches.csv OUTPUT_DIR/combined_cover.csv
```

The official status check and map extraction require internet access. Results are in
`models/experiment_weather_quality.csv` and `models/experiment_ignition_cover.csv`.
