"""Recherche AutoML avec FLAML sur le meme decoupage que le modele manuel (TP04, TP05).

Compare : persistance, foret manuelle (reports/metrics.json) et FLAML.
Le modele gagnant de FLAML est enregistre sous le nom 'hydro-automl' (cloudpickle, comme au TP05).
Usage : python src/automl.py [budget_en_secondes]     (defaut : params.yaml)
"""
import sys
import time
import json
import yaml
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from flaml import AutoML
from sklearn.metrics import mean_absolute_error, r2_score

P = yaml.safe_load(open('params.yaml', encoding='utf-8'))['automl']
budget = int(sys.argv[1]) if len(sys.argv) > 1 else P['budget_s']
train = pd.read_csv('data/prepare/train.csv', index_col='date')
test = pd.read_csv('data/prepare/test.csv', index_col='date')
Xtr, ytr = train.drop(columns='debit_demain'), train['debit_demain']
Xte, yte = test.drop(columns='debit_demain'), test['debit_demain']

a = AutoML()
t0 = time.time()
# split_type='time' : la validation interne de FLAML respecte aussi l'ordre chronologique
a.fit(Xtr, ytr, task='regression', metric='r2', time_budget=budget, seed=P['seed'],
      eval_method='holdout', split_type='time', verbose=0,
      log_file_name=f'reports/flaml_{budget}s.log')
duree = round(time.time() - t0, 1)

modele = a.model.estimator                                  # le modele sous-jacent, sans la machinerie FLAML
pred = modele.predict(Xte)
mets = {'r2': round(r2_score(yte, pred), 4), 'mae': round(mean_absolute_error(yte, pred), 4),
        'rmse': round(float(np.sqrt(np.mean((yte - pred) ** 2))), 4)}
manuel = json.load(open('reports/metrics.json', encoding='utf-8'))
print(f"budget {budget} s | famille retenue : {a.best_estimator} | {mets} | {duree} s")
print(f"manuel (foret)   : R2 {manuel['r2']} MAE {manuel['mae']}")
print(f"persistance      : R2 {manuel['r2_persistance']} MAE {manuel['mae_persistance']}")
joblib.dump(modele, 'models/model_automl.pkl')

mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('hydrosouss')
with mlflow.start_run(run_name=f'automl-{budget}s'):
    mlflow.log_params({'outil': 'flaml', 'budget_s': budget, 'famille': a.best_estimator})
    mlflow.log_params({f'cfg_{k}': v for k, v in a.best_config.items()})
    mlflow.log_metrics({**mets, 'duree_recherche_s': duree})
    mlflow.log_artifact(f'reports/flaml_{budget}s.log')
    info = mlflow.sklearn.log_model(modele, name='model', input_example=Xte.head(3),
                                    registered_model_name='hydro-automl',
                                    serialization_format='cloudpickle')
print('enregistre : hydro-automl, version', info.registered_model_version)
