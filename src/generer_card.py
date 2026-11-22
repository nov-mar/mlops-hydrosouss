"""Ecrit MODEL_CARD.md : les chiffres viennent des fichiers produits, jamais saisis a la main.

Les rubriques descriptives (usage prevu, usages exclus, limites) decrivent la conception
du projet ; relisez-les et completez-les avec vos propres constats avant de les publier.
"""
import json
from pathlib import Path
import mlflow
from mlflow import MlflowClient

mlflow.set_tracking_uri('http://127.0.0.1:5000')
v = MlflowClient().get_model_version_by_alias('hydro-rf', 'production')
run = mlflow.get_run(v.run_id)
mets = json.load(open('reports/metrics.json', encoding='utf-8'))
imp = json.load(open('reports/xai/shap_importance.json', encoding='utf-8'))
top = sorted(imp, key=imp.get, reverse=True)[:3]
run_xai = Path('reports/run_xai.txt').read_text().strip()
pr = run.data.params

Path('MODEL_CARD.md').write_text(f"""# Model Card - hydro-rf (version servie par l'alias production)

## Modele
Nom et version dans le registre MLflow : hydro-rf, version {v.version}
Famille et reglages : foret aleatoire (regression), {pr.get('n_estimators')} arbres, profondeur {pr.get('max_depth')}
Run d'origine (MLflow) : {v.run_id}

## Objectif et usage prevu
Prevoir le debit moyen journalier de demain a la station de Talaint (bassin de Souss-Massa)
a partir de la pluie des {pr.get('lags_pluie')} derniers jours, des {pr.get('lags_debit')} derniers debits et du mois.
Usage : aide a l'anticipation des crues et des periodes sans ecoulement.

## Usages exclus
Alerte de crue officielle ou decision de securite civile sans validation humaine ;
extrapolation a une autre station ; prevision a plus d'un jour.

## Donnees
Source : Portail Open Data Maroc (data.gov.ma), Agence du Bassin Hydraulique de Souss Massa, licence ODbL.
Jeux : debit moyen journalier (Talaint) et pluie journaliere (Talaint).
Empreinte (tag donnees_md5) : {run.data.tags.get('donnees_md5')} ; jours utilises : {run.data.tags.get('donnees_jours')}
Origine : mesures reelles publiees par l'agence de bassin.

## Performances (jeu de test chronologique = dernieres annees)
R2 : {mets['r2']}   MAE : {mets['mae']} m3/s   RMSE : {mets['rmse']} m3/s
Reference "persistance" (demain = aujourd'hui) : R2 {mets['r2_persistance']}   MAE {mets['mae_persistance']} m3/s

## Methodes d'explicabilite
Globale : importance par permutation et SHAP (TreeExplainer, 400 jours de test).
Locale : SHAP (jour de crue et jour sec) et LIME (stabilite testee sur 5 graines).
Variables les plus influentes (SHAP global) : {', '.join(top)}

## Comparaison avec un modele interpretable
A completer apres comparaison avec une regression lineaire ou un arbre court (cf. TP07, activite 5).

## Limites et risques connus
Une seule station ; debits tres asymetriques (beaucoup de jours secs, rares crues) ;
trous dans les series ; les pluies d'une seule station ne decrivent pas tout le bassin ;
lachers de barrage et prelevements absents des donnees. SHAP n'est pas une causalite ; LIME peut etre instable.

## Recommandations d'utilisation et de surveillance
Comparer regulierement a la persistance ; reentrainer quand de nouvelles annees sont publiees ;
toute baisse du R2 sous le seuil de params.yaml bloque l'enregistrement (workflow Prefect, CI).

## Tracabilite
Run des explications (experience hydrosouss-explicabilite) : {run_xai}
Auteurs : ...   Date : ...   Prochaine revue : ...
""", encoding='utf-8')
print('MODEL_CARD.md ecrit (version', v.version + ')')
