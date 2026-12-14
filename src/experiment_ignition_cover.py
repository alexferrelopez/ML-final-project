"""Compare local land cover on identical matched cases.

Run: python src/experiment_ignition_cover.py MATCHED.csv COVER.csv
The 2022 period has been examined before and is an exploratory evaluation.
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

fires = pd.read_csv(sys.argv[1])
cover = pd.read_csv(sys.argv[2])
df = fires.merge(cover, on='id_incendi', how='inner', validate='one_to_one')
df = df[df['cover_pixels'] >= 100].copy()
base = CONJUNTS['E. C + variables del municipi']
extra = ['local_dense_forest', 'local_open_forest', 'local_shrub', 'local_grass', 'local_agriculture', 'local_urban']
settings = {'current': {'max_depth': 2}, 'deeper': {'max_depth': 3, 'min_samples_leaf': 40}}
rows = []
for name, params in settings.items():
    for add_land in (False, True):
        cols = base + (extra if add_land else [])
        model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                          ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                                   learning_rate=0.02, random_state=42, **params))])
        for year in range(2017, 2023):
            train, test = df[df['any'] < year], df[df['any'] == year]
            oof = cross_val_predict(clone(model), train[cols], train['incendi_gran'], groups=train['any'],
                                    cv=GroupKFold(5), method='predict_proba', n_jobs=1)[:, 1]
            threshold = llindar_recall_minim(train['incendi_gran'], oof)
            model.fit(train[cols], train['incendi_gran'])
            pred = model.predict_proba(test[cols])[:, 1]
            y = test['incendi_gran']
            row = {'model': name, 'land_cover': add_land, 'year': year, 'fires': len(y),
                   'large_fires': int(y.sum()), 'average_precision': average_precision_score(y, pred),
                   'recall': recall_score(y, pred >= threshold),
                   'precision': precision_score(y, pred >= threshold, zero_division=0),
                   'alerts': int(np.sum(pred >= threshold)), 'caught': int(np.sum((pred >= threshold) & (y == 1)))}
            rows.append(row)
            print(row, flush=True)
out = Path(__file__).resolve().parents[1] / 'models' / 'experiment_ignition_cover.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('Saved:', out)
