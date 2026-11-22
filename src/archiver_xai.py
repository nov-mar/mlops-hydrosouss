"""Archive les explications dans MLflow, reliees a la version du modele et aux donnees (TP07, activite 6)."""
from pathlib import Path
import json
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri('http://127.0.0.1:5000')
NOM, ALIAS = 'hydro-rf', 'production'
v = MlflowClient().get_model_version_by_alias(NOM, ALIAS)           # QUEL modele est explique
run_modele = mlflow.get_run(v.run_id)
mets = json.load(open('reports/metrics.json', encoding='utf-8'))

mlflow.set_experiment('hydrosouss-explicabilite')
with mlflow.start_run(run_name=f'xai-{NOM}-v{v.version}') as run:
    mlflow.set_tags({'modele': NOM, 'alias': ALIAS, 'modele_version': v.version,
                     'modele_run_id': v.run_id,
                     'donnees_md5': run_modele.data.tags.get('donnees_md5', ''),   # SUR quelles donnees
                     'methodes': 'permutation ; SHAP TreeExplainer ; LIME'})
    mlflow.log_params({'shap_echantillon': 400, 'lime_num_samples': '500 et 2000',
                       'lime_graines': 5, 'permutation_n_repeats': 10})
    mlflow.log_metrics(mets)
    for f in sorted(Path('reports/xai').glob('*.*')):
        mlflow.log_artifact(str(f), artifact_path='explications')
    Path('reports/run_xai.txt').write_text(run.info.run_id)
MlflowClient().set_model_version_tag(NOM, v.version, 'explications_run', run.info.run_id)
print('run', run.info.run_id[:8], ': explications de', NOM, 'v' + v.version, 'archivees')
