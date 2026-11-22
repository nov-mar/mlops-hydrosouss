"""Attache la Model Card au run des explications et a la version du modele (TP07, activite 7)."""
from pathlib import Path
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri('http://127.0.0.1:5000')
c = MlflowClient()
v = c.get_model_version_by_alias('hydro-rf', 'production')
run_id = Path('reports/run_xai.txt').read_text().strip()
with mlflow.start_run(run_id=run_id):                       # on rouvre le run des explications
    mlflow.log_artifact('MODEL_CARD.md')
card = Path('MODEL_CARD.md').read_text(encoding='utf-8')
c.update_model_version('hydro-rf', v.version, description=card)   # visible dans le registre
c.set_model_version_tag('hydro-rf', v.version, 'model_card', 'MODEL_CARD.md, run ' + run_id[:8])
print('Model Card attachee a hydro-rf v' + v.version, 'et au run', run_id[:8])
