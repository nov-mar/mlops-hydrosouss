"""Journalise l'execution dans MLflow et enregistre le modele SI la regle de validation est respectee.

Reprend : la regle de validation du TP2 (seuil dans params.yaml), le lien run <-> donnees
par l'empreinte md5 du TP3 (ticket data/raw.dvc), le registre de modeles du TP2.
Prerequis : serveur MLflow lance (http://127.0.0.1:5000) et dvc repro execute.
"""
import json
import hashlib
import subprocess
from pathlib import Path
import yaml
import joblib
import pandas as pd
import mlflow
import mlflow.sklearn

P = yaml.safe_load(open('params.yaml', encoding='utf-8'))
mets = json.load(open('reports/metrics.json', encoding='utf-8'))
commit = subprocess.getoutput('git rev-parse --short HEAD')
ticket = Path('data/raw.dvc')
if ticket.exists():                                    # empreinte reelle des donnees brutes (DVC)
    md5 = yaml.safe_load(ticket.read_text(encoding='utf-8'))['outs'][0]['md5']
else:                                                  # sinon : empreinte du fichier charge
    md5 = hashlib.md5(Path('data/hydro.csv').read_bytes()).hexdigest()
hydro = pd.read_csv('data/hydro.csv', parse_dates=['date'])
exemple = pd.read_csv('data/prepare/test.csv', index_col='date').drop(columns='debit_demain').head(3)

mlflow.set_tracking_uri('http://127.0.0.1:5000')
mlflow.set_experiment('hydrosouss')
seuil = P['validation']['seuil_r2']
with mlflow.start_run(run_name=f"rf-donnees-{md5[:8]}") as run:
    mlflow.log_params({**P['entrainement'], **P['preparation']})
    mlflow.log_param('seuil_r2', seuil)
    mlflow.log_metrics(mets)
    mlflow.set_tags({'commit': commit, 'donnees_md5': md5,
                     'donnees_jours': len(hydro), 'station': 'Talaint',
                     'source': 'data.gov.ma - ABH Souss Massa (ODbL)'})
    mlflow.log_artifact('reports/obs_vs_pred.png')
    mlflow.log_artifact('dvc.lock')                    # photo complete du pipeline
    if mets['r2'] >= seuil:                            # REGLE DE VALIDATION
        mlflow.sklearn.log_model(joblib.load('models/model.pkl'), name='model',
                                 input_example=exemple, registered_model_name='hydro-rf',
                                 skops_trusted_types=['sklearn.tree._tree.Tree'])
        mlflow.set_tag('statut', 'accepte')
        print(f"modele accepte (R2 {mets['r2']} >= {seuil}) et enregistre : hydro-rf")
        refuse = False
    else:
        mlflow.set_tag('statut', 'refuse')
        refuse = True
if refuse:
    raise SystemExit(f"modele refuse : R2 {mets['r2']} < seuil {seuil}")
