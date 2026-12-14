"""Compare current wind substitution, nearby observed wind, and missing-data flags.

Run: python src/experiment_weather_quality.py PROJECT.csv FLAGS.csv ALTERNATIVES.csv
The 2022-24 evaluation has been inspected previously and is exploratory.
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
flags = pd.read_csv(sys.argv[2])
alt = pd.read_csv(sys.argv[3]).rename(columns={'vent_mitja_est': 'alternative_wind', 'ratxa_max_est': 'alternative_gust'})
df = df.merge(flags, on='id_incendi', validate='one_to_one').merge(alt, on='id_incendi', validate='one_to_one')
base = CONJUNTS['E. C + variables del municipi']
flag_cols = ['station_wind_missing', 'station_gust_missing', 'station_et0_missing']
rows = []
for alternate in (False, True):
    for include_flags in (False, True):
        data = df.copy()
        if alternate:
            data['vent_mitja_est'] = data['alternative_wind']
            data['ratxa_max_est'] = data['alternative_gust']
        cols = base + (flag_cols if include_flags else [])
        model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                          ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                                   learning_rate=0.02, max_depth=2, random_state=42))])
        for year in list(range(2017, 2022)) + [2022]:
            train = data[data['any'] < year]
            test = data[data['any'] == year] if year < 2022 else data[data['any'] >= year]
            oof = cross_val_predict(clone(model), train[cols], train.incendi_gran, groups=train['any'],
                                    cv=GroupKFold(5), method='predict_proba', n_jobs=1)[:, 1]
            threshold = llindar_recall_minim(train.incendi_gran, oof)
            model.fit(train[cols], train.incendi_gran)
            pred = model.predict_proba(test[cols])[:, 1]
            y = test.incendi_gran
            row = {'alternative_wind': alternate, 'quality_flags': include_flags,
                   'period': str(year) if year < 2022 else '2022-2024', 'fires': len(y),
                   'large_fires': int(y.sum()), 'average_precision': average_precision_score(y, pred),
                   'recall': recall_score(y, pred >= threshold),
                   'precision': precision_score(y, pred >= threshold, zero_division=0),
                   'alerts': int(np.sum(pred >= threshold)), 'caught': int(np.sum((pred >= threshold) & (y == 1)))}
            rows.append(row)
            print(row, flush=True)
out = Path(__file__).resolve().parents[1] / 'models' / 'experiment_weather_quality.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('Saved:', out)
