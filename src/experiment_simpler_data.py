"""Compare smaller input sets and complete-weather training on identical test fires.

Run: python src/experiment_simpler_data.py DETECTION_DATA.csv
The 2022 evaluation has been inspected previously and is exploratory.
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
from features import make_preprocessor
from modelatge import llindar_recall_minim

df = pd.read_csv(sys.argv[1])
recent = ['live_temp', 'live_humidity', 'live_wind', 'live_gust']
place_time = ['weather_distance', 'dia_any_sin', 'dia_any_cos', 'cap_de_setmana',
              'incendis_comarca_7d', 'altitud_municipi', 'log_densitat', 'lat', 'lon']
rain = ['station_history_pluja_7d', 'station_history_pluja_30d',
        'station_history_pluja_90d', 'station_history_dies_sense_pluja']
previous_weather = ['previous_temp_max', 'previous_hr_min', 'previous_vent_mitja',
                    'previous_ratxa_max', 'previous_precipitacio', 'station_history_balanc_hidric_30d']
sets = {'recent_location': recent + place_time,
        'recent_location_rain': recent + place_time + rain,
        'full_detection_model': previous_weather[:5] + rain + previous_weather[5:] + place_time + recent}
rows = []
for name, cols in sets.items():
    for complete in (False, True):
        model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                          ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                                   learning_rate=0.02, max_depth=2, random_state=42))])
        for year in range(2017, 2023):
            train, test = df[df['any'] < year], df[df['any'] == year]
            train_before = len(train)
            if complete:
                train = train.dropna(subset=recent)
            oof = cross_val_predict(clone(model), train[cols], train.incendi_gran, groups=train['any'],
                                    cv=GroupKFold(5), method='predict_proba', n_jobs=1)[:, 1]
            threshold = llindar_recall_minim(train.incendi_gran, oof)
            model.fit(train[cols], train.incendi_gran)
            p = model.predict_proba(test[cols])[:, 1]
            y = test.incendi_gran
            row = {'features': name, 'complete_weather_training_only': complete, 'year': year,
                   'train_total': train_before, 'train_used': len(train), 'train_large': int(train.incendi_gran.sum()),
                   'test_fires': len(y), 'test_large': int(y.sum()), 'average_precision': average_precision_score(y, p),
                   'recall': recall_score(y, p >= threshold),
                   'precision': precision_score(y, p >= threshold, zero_division=0),
                   'caught': int(np.sum((p >= threshold) & (y == 1))), 'alerts': int(np.sum(p >= threshold))}
            rows.append(row)
            print(row, flush=True)
out = Path(__file__).resolve().parents[1] / 'models' / 'experiment_simpler_data.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('Saved:', out, flush=True)
