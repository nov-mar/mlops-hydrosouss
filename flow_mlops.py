"""Workflow Prefect de reentrainement (TP06) : dvc repro -> metriques -> regle de qualite -> registre -> notification."""
import os
import sys
import json
import subprocess
import yaml
from prefect import flow, task, get_run_logger

# Force l'UTF-8 dans les sous-processus (evite l'erreur d'emoji sous Windows)
ENV_UTF8 = {**os.environ, 'PYTHONUTF8': '1'}


@task(retries=2, retry_delay_seconds=10)             # 2 reessais si le pipeline echoue
def rejouer_pipeline():
    r = subprocess.run([sys.executable, '-m', 'dvc', 'repro'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env=ENV_UTF8)
    get_run_logger().info(r.stdout[-1500:])
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-800:])
    return 'pipeline rejoue'


@task
def lire_metriques():
    with open('reports/metrics.json', encoding='utf-8') as f:
        return json.load(f)


@task                                                  # aucun reessai : un mauvais modele ne s'ameliore pas en reessayant
def valider(mets):
    with open('params.yaml', encoding='utf-8') as f:
        seuil = yaml.safe_load(f)['validation']['seuil_r2']
    if mets['r2'] < seuil:                             # la regle de qualite
        raise ValueError(f"R2 {mets['r2']} < seuil {seuil} : modele refuse")
    get_run_logger().info(f"R2 {mets['r2']} >= seuil {seuil} : modele accepte")
    return True


@task
def enregistrer():                                     # journalise dans MLflow et enregistre hydro-rf
    r = subprocess.run([sys.executable, 'src/journaliser.py'],
                       capture_output=True, text=True, encoding='utf-8', errors='replace',
                       env=ENV_UTF8)
    if r.returncode != 0:
        raise RuntimeError(r.stdout[-500:] + r.stderr[-800:])
    return 'modele enregistre'


@task
def notifier(mets):
    get_run_logger().info(f"NOTIFICATION equipe : nouveau modele valide, R2 = {mets['r2']}")


@flow(name='reentrainement-hydrosouss', log_prints=True)
def reentrainement():
    rejouer_pipeline()
    mets = lire_metriques()
    valider(mets)                                      # leve une erreur -> la suite ne s'execute pas
    enregistrer()
    notifier(mets)


if __name__ == '__main__':
    reentrainement()
