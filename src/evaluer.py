"""Etape 3 du pipeline : evaluer sur les annees de test et comparer a la persistance.

La "persistance" est le modele le plus simple : debit de demain = debit d'aujourd'hui.
Un modele qui ne la bat pas n'apporte rien. Sorties : reports/metrics.json et
reports/obs_vs_pred.png.
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')                                 # pas de fenetre graphique
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

test = pd.read_csv('data/prepare/test.csv', index_col='date', parse_dates=['date'])
X, y = test.drop(columns='debit_demain'), test['debit_demain']
modele = joblib.load('models/model.pkl')
pred = modele.predict(X)
persistance = X['debit_j0']

mets = {'r2': round(r2_score(y, pred), 4),
        'mae': round(mean_absolute_error(y, pred), 4),
        'rmse': round(float(np.sqrt(mean_squared_error(y, pred))), 4),
        'r2_persistance': round(r2_score(y, persistance), 4),
        'mae_persistance': round(mean_absolute_error(y, persistance), 4)}
os.makedirs('reports', exist_ok=True)
json.dump(mets, open('reports/metrics.json', 'w'), indent=2)

plt.figure(figsize=(9, 3.5))
plt.plot(y.index, y.values, label='observe', linewidth=1)
plt.plot(y.index, pred, label='prevu (foret)', linewidth=1, alpha=.8)
plt.ylabel('debit moyen journalier (m3/s)'); plt.legend(); plt.tight_layout()
plt.savefig('reports/obs_vs_pred.png', dpi=110)
print('evaluation :', mets)
