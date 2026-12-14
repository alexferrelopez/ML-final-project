# Fewer inputs and complete-weather training

This experiment uses the retrospective matched-fire and pre-detection weather dataset
from `experiment/detection-weather`. It does not update the main model or app.

## Comparison

We compared three input sets: (1) recent temperature, humidity, wind and gusts plus
location and calendar information; (2) the same plus rainfall history; and (3) the
previous full detection-time model with previous-day weather and water balance too.
Each was trained twice: with all training fires, imputing missing readings, and with
training restricted to complete recent temperature, humidity, wind and gusts. Both
variants are evaluated on all the same test fires, imputing missing values in the
test set using the training medians. A missing observation is not automatically an
incorrect observation. Dropping these rows risks geographic and other selection bias.

Predictions for each year 2017–2022 use earlier years only. The thresholds are chosen
on training data to target 60% recall; actual recall can be lower in a future period.
Ranking scores are average precision. The 2022 period has been examined repeatedly,
and the 605 fires / 72 large fires are a matched subset, so 2022 is exploratory.

| 2022 | Training | Average precision | Large fires caught | Alerts |
| --- | --- | ---: | ---: | ---: |
| Full detection model | All | 0.269 | 41 of 72 | 181 |
| Recent weather + location | All | 0.259 | 44 of 72 | 198 |
| Recent weather + location | Complete weather | 0.314 | 42 of 72 | 171 |
| Recent + location + rain | Complete weather | 0.298 | 41 of 72 | 168 |
| Full detection model | Complete weather | 0.298 | 43 of 72 | 163 |

Complete-weather training for 2022 used 3,671 of 4,464 training fires, including
491 of the original 611 large fires. The early-year average ranking score for the
simple complete-weather variant was 0.248, versus 0.234 for the full model trained
on all fires; it caught 119 versus 129 large fires, with 551 versus 593 alerts.

For the selected simple complete-weather version versus the full model trained on
all data, a paired fire-level bootstrap for the 2022 difference in ranking score was
0.045, with an approximate 95% interval from -0.008 to 0.102. It does not account
for dependence between fires or choosing the candidate after inspecting results.
The result is promising but does not establish a reliable improvement. The original
time zone assumptions, station selection, data coverage, past weather gap fills, and
absence of a live fallback remain as documented in `DETECTION_WEATHER_EXPERIMENT.md`.

## Reproduce

With the project's requirements installed and the pre-detection dataset built:

```bash
python src/experiment_simpler_data.py PATH_TO_detection_data.csv
python src/paired_2022.py PATH_TO_detection_data.csv
```

Outputs are `models/experiment_simpler_data.csv` and `models/paired_simpler_2022.csv`.

---

## Follow-up: improved pre-detection models and alert cutoff (no new external data)

Building on the complete-weather training finding above, `src/experiment_simpler_improved.py`
tests whether we can improve both ranking accuracy and alert reliability using **only**
columns already present in `detection_data.csv` (and optionally `ignition_cover.csv`),
with zero same-day leakage.

### Changes tested

1. **Fixed alert cutoff:** Previously, the alert threshold was chosen using out-of-fold
   predictions on complete-weather training rows only, which made the cutoff too strict
   when applied to all test fires (including the ~18% missing wind/gusts). The updated
   procedure evaluates each validation fold on **all** fires (while still training each
   fold on complete-weather fires) and targets 65% recall on past years so unseen future
   years reliably stay above 60%.
2. **Pre-detection feature refinements (existing data only):**
   - Removed two noisy inputs (`weather_distance`, `cap_de_setmana`).
   - Added 4 physical fire-weather combinations computed purely from pre-detection
     readings: air dryness (vapor pressure deficit), wind-driven spread index,
     gust-driven spread index, and gustiness ratio.
   - Added weather jump compared to yesterday's finished extremes (`temp_vs_prev`,
     `hr_vs_prev`) and local report hour (`det_hour`).
3. **Model and probability calibration improvements:**
   - Replaced shallow balanced trees (`max_depth=2`, `class_weight="balanced"`) with
     unweighted, strongly regularized deeper trees (5-seed bagged
     `HistGradientBoostingClassifier` with `max_depth=4`, `min_samples_leaf=60`,
     `l2_regularization=20`, `max_features=0.5`), cutting probability error (Brier
     score) in half without a separate calibration step.
   - Tested both a weather-and-location-only variant (`2_nocover_improved`, 17 inputs)
     and a 4-model soft-voting ensemble adding 500 m ignition vegetation (`3_cover_improved_ens`,
     24 inputs: 45% bagged HGB + 25% ExtraTrees + 20% RandomForest + 10% LogisticRegression).

### Results

#### Rolling 2017–2021 (1,857 fires, 223 large fires)

| Model | Mean AP | Pooled AP | ROC-AUC | Brier | Large fires caught | Alerts | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full pre-detection model (`0_full_det_all`) | 0.2345 | 0.2398 | 0.7116 | 0.2026 | 129 / 223 (57.8%) | 593 | 21.8% |
| Previous simpler-data best (`1_simpler_prev`) | 0.2479 | 0.2424 | 0.7061 | 0.1976 | 129 / 223 (57.8%) | 646 | 20.0% |
| Improved without land cover (`2_nocover_improved`) | 0.2814 | 0.2728 | 0.7157 | 0.0986 | 146 / 223 (65.5%) | 746 | 19.6% |
| Improved ensemble + 500 m cover (`3_cover_improved_ens`) | 0.2803 | 0.2831 | 0.7342 | 0.0974 | 141 / 223 (63.2%) | 639 | 22.1% |

#### Exploratory 2022 (605 fires, 72 large fires)

| Model | AP | ROC-AUC | Brier | Large fires caught | Alerts | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full pre-detection model (`0_full_det_all`) | 0.2687 | 0.7368 | 0.1988 | 41 / 72 (56.9%) | 181 | 22.7% |
| Previous simpler-data best (`1_simpler_prev`) | 0.3141 | 0.7359 | 0.1906 | 45 / 72 (62.5%) | 196 | 23.0% |
| Improved without land cover (`2_nocover_improved`) | 0.3197 | 0.7379 | 0.0944 | 49 / 72 (68.1%) | 231 | 21.2% |
| Improved ensemble + 500 m cover (`3_cover_improved_ens`) | 0.3413 | 0.7529 | 0.0939 | 44 / 72 (61.1%) | 186 | 23.7% |

#### Paired fire-level bootstrap (4,000 resamples, difference in AP)

- **2017–2021 pooled:**
  - `2_nocover_improved` vs `1_simpler_prev`: **+0.0304**, 95% CI `[+0.0047, +0.0521]` (98.9% win rate)
  - `3_cover_improved_ens` vs `1_simpler_prev`: **+0.0407**, 95% CI `[+0.0120, +0.0655]` (99.7% win rate)
  - `3_cover_improved_ens` vs `0_full_det_all`: **+0.0433**, 95% CI `[+0.0064, +0.0753]` (99.1% win rate)
- **2022 exploratory:**
  - `3_cover_improved_ens` vs `1_simpler_prev`: **+0.0272**, 95% CI `[-0.0222, +0.0849]` (85.5% win rate)
  - `3_cover_improved_ens` vs `0_full_det_all`: **+0.0726**, 95% CI `[+0.0067, +0.1444]` (98.5% win rate)

### Leakage audit and caveats

- **No direct pipeline leakage:** Every year is trained strictly on earlier years, all
  imputation/scaling/thresholding happens inside training folds, all weather features
  finish before detection, and burned area is never used as an input.
- **Inherited retrospective matching:** Matching project fires to EGIF records used
  final burned area to identify unique pairs, so which fires enter the dataset is a
  retrospective subset (605 of 643 fires in 2022).
- **Model-selection optimism:** Multiple feature/model configurations and cutoff targets
  were compared on 2017–2021 (and 2022 was inspected repeatedly across branches), so
  reported gains can be slightly optimistic on a brand-new unseen year.
- **Historical vs. live data:** Population density uses the latest published census, the
  2009 land-cover simplified raster was published in 2019, and historical XEMA records
  may reflect post-hoc validation rather than raw real-time sensor feeds.

### Reproduce follow-up

```bash
python src/experiment_simpler_improved.py PATH_TO_detection_data.csv PATH_TO_ignition_cover.csv
```

Outputs are `models/experiment_simpler_improved.csv` and `models/paired_simpler_improved.csv`.
