"""Estimate uncertainty of the exploratory 2022 difference in ranking scores.

Run: python src/paired_2022.py DETECTION_DATA.csv
The preferred variant was identified after inspecting this period; this interval
does not account for trying multiple models or same-day correlations.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from features import make_preprocessor

df = pd.read_csv(sys.argv[1])
recent = ['live_temp', 'live_humidity', 'live_wind', 'live_gust']
place = ['weather_distance', 'dia_any_sin', 'dia_any_cos', 'cap_de_setmana',
         'incendis_comarca_7d', 'altitud_municipi', 'log_densitat', 'lat', 'lon']
old = ['previous_temp_max', 'previous_hr_min', 'previous_vent_mitja', 'previous_ratxa_max', 'previous_precipitacio',
       'station_history_pluja_7d', 'station_history_pluja_30d', 'station_history_pluja_90d',
       'station_history_dies_sense_pluja', 'station_history_balanc_hidric_30d']
train, test = df[df['any'] <= 2021], df[df['any'] == 2022]
probs = []
for cols, fit in [(old + place + recent, train), (recent + place, train.dropna(subset=recent))]:
    model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                      ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                               learning_rate=0.02, max_depth=2, random_state=42))])
    model.fit(fit[cols], fit.incendi_gran)
    probs.append(model.predict_proba(test[cols])[:, 1])
y = test.incendi_gran.to_numpy()
rng = np.random.default_rng(42)
diffs = []
for _ in range(2000):
    idx = rng.integers(0, len(y), len(y))
    if y[idx].sum():
        diffs.append(average_precision_score(y[idx], probs[1][idx]) - average_precision_score(y[idx], probs[0][idx]))
result = {'current_score': average_precision_score(y, probs[0]), 'simpler_score': average_precision_score(y, probs[1]),
          'difference': average_precision_score(y, probs[1]) - average_precision_score(y, probs[0]),
          'bootstrap_low': np.percentile(diffs, 2.5), 'bootstrap_high': np.percentile(diffs, 97.5)}
out = Path(__file__).resolve().parents[1] / 'models' / 'paired_simpler_2022.csv'
pd.DataFrame([result]).to_csv(out, index=False)
print(result)
