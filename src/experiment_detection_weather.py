"""Compare before-detection weather using identical matched fire records.

Run: python src/experiment_detection_weather.py DETECTION_DATA.csv
The 2022 evaluation was previously inspected and remains exploratory.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from features import CONJUNTS, make_preprocessor
from modelatge import llindar_recall_minim

df = pd.read_csv(sys.argv[1])
previous = ['previous_temp_max', 'previous_hr_min', 'previous_vent_mitja', 'previous_ratxa_max', 'previous_precipitacio',
            'station_history_pluja_7d', 'station_history_pluja_30d', 'station_history_pluja_90d',
            'station_history_dies_sense_pluja', 'station_history_balanc_hidric_30d',
            'weather_distance', 'dia_any_sin', 'dia_any_cos', 'cap_de_setmana', 'incendis_comarca_7d',
            'altitud_municipi', 'log_densitat', 'lat', 'lon']
current = ['live_temp', 'live_humidity', 'live_wind', 'live_gust']
variants = {'previous_days': previous, 'previous_plus_detection': previous + current,
            'full_day_reference_unavailable_at_detection': CONJUNTS['E. C + variables del municipi']}
rows = []
for name, cols in variants.items():
    model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                      ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                               learning_rate=0.02, max_depth=2, random_state=42))])
    for year in range(2017, 2023):
        train, test = df[df['any'] < year], df[df['any'] == year]
        p_oof = cross_val_predict(clone(model), train[cols], train.incendi_gran, groups=train['any'],
                                  cv=GroupKFold(5), method='predict_proba', n_jobs=1)[:, 1]
        threshold = llindar_recall_minim(train.incendi_gran, p_oof)
        model.fit(train[cols], train.incendi_gran)
        p = model.predict_proba(test[cols])[:, 1]
        y = test.incendi_gran
        row = {'model': name, 'year': year, 'fires': len(y), 'large_fires': int(y.sum()),
               'average_precision': average_precision_score(y, p), 'recall': recall_score(y, p >= threshold),
               'precision': precision_score(y, p >= threshold, zero_division=0),
               'caught': int(np.sum((p >= threshold) & (y == 1))), 'alerts': int(np.sum(p >= threshold))}
        rows.append(row)
        print(row, flush=True)
out = Path(__file__).resolve().parents[1] / 'models' / 'experiment_detection_weather.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('Saved:', out)
