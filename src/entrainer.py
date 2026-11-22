"""Etape 2 du pipeline : entrainer la foret aleatoire (regression du debit de demain).

Ne lit QUE data/prepare/train.csv : elle ne refait jamais le decoupage (cf. TP2).
"""
import os
import yaml
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

p = yaml.safe_load(open('params.yaml', encoding='utf-8'))['entrainement']
train = pd.read_csv('data/prepare/train.csv', index_col='date')
X, y = train.drop(columns='debit_demain'), train['debit_demain']

modele = RandomForestRegressor(n_estimators=p['n_estimators'], max_depth=p['max_depth'],
                               random_state=p['random_state'], n_jobs=-1).fit(X, y)
os.makedirs('models', exist_ok=True)
joblib.dump(modele, 'models/model.pkl')
print('entrainement : modele ecrit dans models/model.pkl |', X.shape[1], 'variables')
