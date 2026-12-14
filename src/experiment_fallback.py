"""Evaluate a fallback when a fire has no matched starting-point cover.

Run: python src/experiment_fallback.py PROJECT.csv MATCHED.csv COVER.csv
The availability pattern is retrospective (matching uses final area); it is not a
simulation of which locations will be available when an alert occurs.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from features import CONJUNTS, make_preprocessor
from modelatge import llindar_recall_minim

full = pd.read_csv(sys.argv[1])
matched = pd.read_csv(sys.argv[2])
cover = pd.read_csv(sys.argv[3])
matched = matched.merge(cover, on='id_incendi', how='inner', validate='one_to_one')
matched = matched[matched.cover_pixels >= 100]
base = CONJUNTS['E. C + variables del municipi']
extra = ['local_dense_forest', 'local_open_forest', 'local_shrub', 'local_grass', 'local_agriculture', 'local_urban']


def train(data, cols):
    model = Pipeline([('pre', make_preprocessor(cols, [], scale=False)),
                      ('clf', HistGradientBoostingClassifier(class_weight='balanced', max_iter=300,
                               learning_rate=0.02, max_depth=2, random_state=42))])
    trainset = data[data['any'] <= 2021]
    oof = cross_val_predict(clone(model), trainset[cols], trainset.incendi_gran,
                            groups=trainset['any'], cv=GroupKFold(5),
                            method='predict_proba', n_jobs=1)[:, 1]
    threshold = llindar_recall_minim(trainset.incendi_gran, oof)
    return model.fit(trainset[cols], trainset.incendi_gran), threshold


baseline, t_base = train(full, base)
enhanced, t_enhanced = train(matched, base + extra)
test = full[full['any'] == 2022].copy()
test = test.merge(cover, on='id_incendi', how='left', validate='one_to_one')
eligible = matched[matched['any'] == 2022]['id_incendi']
test['local_available'] = test.id_incendi.isin(eligible)
test['baseline_alert'] = baseline.predict_proba(test[base])[:, 1] >= t_base
test['hybrid_alert'] = test.baseline_alert
idx = test.local_available
test.loc[idx, 'hybrid_alert'] = enhanced.predict_proba(test.loc[idx, base + extra])[:, 1] >= t_enhanced
rows = []
for strategy in ('baseline_alert', 'hybrid_alert'):
    pred, y = test[strategy], test.incendi_gran
    row = {'strategy': strategy, 'fires': len(y), 'large_fires': int(y.sum()), 'alerts': int(pred.sum()),
           'caught': int((pred & (y == 1)).sum()), 'recall': recall_score(y, pred),
           'precision': precision_score(y, pred, zero_division=0), 'location_available': int(idx.sum())}
    rows.append(row)
    print(row, flush=True)
out = Path(__file__).resolve().parents[1] / 'models' / 'experiment_fallback.csv'
pd.DataFrame(rows).to_csv(out, index=False)
print('Saved:', out)
