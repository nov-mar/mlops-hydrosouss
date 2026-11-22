# HydroSouss — prévoir le débit de l'oued à partir des pluies (Souss-Massa)

Projet de *Déploiement d'applications intelligentes* (5IASD). Il reprend, étape par étape, la chaîne
vue en cours et en TP : **Git → DVC → MLflow → AutoML (FLAML) → SHAP/LIME + Model Card → Prefect →
GitHub Actions → FastAPI → Docker → Kubernetes (kind)**.

**Problématique.** Comment prévoir le débit moyen journalier de demain à la station de Talaint à partir
des pluies récentes, et rendre cette prévision disponible sous forme d'un service conteneurisé,
versionné, expliqué et surveillé ?

**Données (data.gov.ma, Agence du Bassin Hydraulique de Souss Massa, licence ODbL)**
- Débit moyen journalier de la station TALAINT (1993-2024) : https://data.gov.ma/data/dataset/debit-moyen-journalier-de-la-station-talaint-1993-2024
- Pluie journalière de la station TALAINT (2007-2024) : https://data.gov.ma/data/dataset/pluie-journaliere-de-la-station-talaint-2007-2024

Source à citer : « Portail Open Data Maroc (data.gov.ma), Agence du Bassin Hydraulique de Souss Massa, licence ODbL ».

---

## 1. Ce qui a été vérifié, et ce qui ne l'a pas été

| Élément | Statut |
|---|---|
| Pipeline `charger → preparer → entrainer → evaluer` avec `dvc repro` | **exécuté** (sur de fausses données synthétiques de même forme) |
| Relance partielle DVC, scénario « CI » (données brutes régénérées sans `dvc pull`) | **exécuté** |
| MLflow : journalisation, règle de validation, registre `hydro-rf`, alias `production` | **exécuté** |
| AutoML FLAML → registre `hydro-automl` | **exécuté** (budget 15 s) |
| SHAP, LIME, permutation, archivage MLflow, Model Card attachée à la version | **exécuté** |
| Workflow Prefect (succès, et échec sur la règle de qualité) | **exécuté** |
| API FastAPI : `/health`, `/predict`, erreurs 422 | **exécuté** (client de test FastAPI) |
| **Lecture des vrais fichiers XLSX de data.gov.ma** | **NON vérifié** : je n'ai pas pu en lire le contenu (fichiers binaires). `src/charger.py` reconnaît deux mises en page plausibles (annuaire jours × mois, ou colonne dates + valeurs). Lancez `src/inspecter_donnees.py` : si votre fichier est différent, ne modifiez **que** `src/charger.py`. |
| `src/telecharger.py` (API CKAN du portail) | **NON testé** (pas d'accès réseau au portail depuis mon environnement). Repli : télécharger les fichiers à la main depuis les deux pages ci-dessus. |
| Dockerfile, manifestes Kubernetes, workflow GitHub Actions | **NON exécutés** ici (ni Docker, ni kind, ni GitHub). Ils reprennent fidèlement le TP08 et le TP06. |
| **Résultats sur les vraies données** | **Inconnus.** `seuil_r2: 0.50` dans `params.yaml` est provisoire : ajustez-le après la première exécution et justifiez-le. |

> Sur les fausses données, la **persistance** (« demain = aujourd'hui ») égale presque la forêt. C'est
> fréquent pour les séries hydrologiques : comparez toujours à la persistance (`metrics.json` la
> contient) et commentez honnêtement le résultat, même s'il est décevant.

## 2. Ce qui vient du cours, et ce qui en diffère

Tout vient de vos TP, sauf les adaptations nécessaires ci-dessous :

| Besoin | Source dans le cours |
|---|---|
| venv, `requirements.txt`, Git, `.gitignore` | TP1, TP2 |
| `params.yaml`, règle de validation par seuil | TP2 (`seuil_f1` → ici `seuil_r2`) |
| `dvc add`, remote, `dvc.yaml`, `dvc repro`, `metrics`, empreinte md5 liée à MLflow | TP3 |
| MLflow : suivi, registre, alias `production` | TP2, TP5 |
| FLAML, enregistrement `cloudpickle`, comparaison manuel / AutoML | TP04, TP05 |
| SHAP, LIME, permutation, archivage MLflow, Model Card | TP07 |
| Workflow Prefect, planification cron, GitHub Actions | TP06 |
| FastAPI + `/health` + `/predict`, Dockerfile, ordre des couches, Kubernetes (kind) | TP08, chapitres 7 et 7bis |

**Adaptations (à mentionner à l'oral) :**
1. **Régression au lieu de classification** : `RandomForestRegressor`, métriques R², MAE, RMSE (le cours utilise F1 pour la fraude).
2. **Découpage chronologique** (les dernières années servent au test) au lieu d'un découpage aléatoire : on ne mélange pas les jours d'une série temporelle.
3. **`src/charger.py` / `src/telecharger.py`** : le cours utilise des données générées par script ; ici elles viennent de data.gov.ma.
4. **Pas de Streamlit ni d'hébergement cloud** : ils n'ont pas été vus en cours. L'interface est la page `/docs` générée par FastAPI (TP08) ; le déploiement est Docker + Kubernetes local (kind).

## 3. Arborescence

```
hydrosouss/
├── params.yaml  dvc.yaml  requirements.txt  requirements-api.txt  requirements-ci.txt
├── src/  inspecter_donnees  telecharger  charger  preparer  entrainer  evaluer
│        journaliser  promouvoir  automl  expliquer  archiver_xai  generer_card  publier_card
├── flow_mlops.py  planifier.py  verifier_qualite.py     (Prefect, qualité)
├── .github/workflows/ci.yml                             (GitHub Actions)
├── api/  main.py  client.py   Dockerfile   k8s/ deployment.yaml  service.yaml
├── reports/comparatif.md                                (à compléter)
└── tests/fabriquer_donnees_test.py                      (FAUSSES données, essai à blanc)
```

## 4. Exécution pas à pas (Windows PowerShell, comme aux TP)

Python 3.10 à 3.13 conseillé (SHAP, FLAML : cf. TP04 et TP07). Dans chaque terminal : `cd` dans le projet puis `.venv\Scripts\Activate.ps1`.

### Étape 0 — Environnement et dépôt
```powershell
cd $HOME\Documents\mlops-workspace
# dézippez le projet ici, puis :
cd hydrosouss
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
git init; git branch -M main
dvc init
git add .; git commit -m "chore: structure initiale HydroSouss"
```

### Étape 1 — Récupérer et inspecter les données
```powershell
python src/telecharger.py           # ou téléchargement manuel dans data\raw\debit et data\raw\pluie
python src/inspecter_donnees.py     # REGARDEZ la structure des fichiers
python src/charger.py               # écrit data\hydro.csv et affiche les dates et les trous
```
*Essai à blanc facultatif* (vérifier l'installation sans les vraies données) :
`python tests/fabriquer_donnees_test.py` puis `python src/charger.py data_test/raw data_test/hydro.csv`.
Ces données sont **fausses** ; ne les utilisez jamais pour le rendu.

### Étape 2 — Versionner les données (TP3)
```powershell
dvc add data/raw
git add data/raw.dvc data/.gitignore
git commit -m "data: donnees brutes Talaint (data.gov.ma)"
New-Item -ItemType Directory -Force ../dvc-stockage | Out-Null
dvc remote add -d stockage ../dvc-stockage
dvc push
git add .dvc/config; git commit -m "chore: stockage distant DVC"
```

### Étape 3 — Rejouer le pipeline (TP3)
```powershell
dvc repro
python -c "import json; print(json.load(open('reports/metrics.json')))"
git add dvc.yaml dvc.lock reports/metrics.json data/prepare/.gitignore models/.gitignore reports/.gitignore data/.gitignore
git commit -m "feat: pipeline DVC"; dvc push
```
Changez `max_depth` dans `params.yaml`, relancez `dvc repro` et `dvc metrics diff` : seules les étapes concernées sont rejouées.
Ajustez ensuite `validation.seuil_r2` et justifiez votre choix.

### Étape 4 — MLflow : suivi, registre, alias (TP2, TP3)
```powershell
# Terminal 1 (laisser ouvert)
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts
# Terminal 2
python src/journaliser.py            # refuse le modèle si R2 < seuil ; sinon l'enregistre : hydro-rf
python src/promouvoir.py hydro-rf    # alias production
```

### Étape 5 — AutoML (TP04, TP05)
```powershell
python src/automl.py 10
python src/automl.py 60
```
Complétez `reports/comparatif.md` (persistance, forêt, FLAML) et rédigez la décision en 5 lignes.

### Étape 6 — Explicabilité et auditabilité (TP07)
```powershell
python src/expliquer.py       # permutation, SHAP global/local, LIME (5 graines) -> reports\xai\
python src/archiver_xai.py    # explications archivées dans MLflow, liées à la version du modèle
python src/generer_card.py    # écrit MODEL_CARD.md (relisez et complétez les rubriques)
python src/publier_card.py    # Model Card attachée à la version du modèle
git add MODEL_CARD.md reports/xai reports/comparatif.md src; git commit -m "docs: explications et model card"
```

### Étape 7 — Orchestration Prefect (TP06)
```powershell
# Terminal 1 : serveur Prefect (MLflow doit aussi tourner)
prefect server start
# Terminal 2
prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
python flow_mlops.py
# Terminal 3 : exécution planifiée chaque lundi à 6 h (UTC)
python planifier.py
```
Pour voir l'arrêt automatique : mettez `seuil_r2: 0.99`, relancez, observez l'échec de la tâche `valider`, puis remettez la bonne valeur.

### Étape 8 — Intégration continue (TP06)
Créez un dépôt public `mlops-hydrosouss` (vide), puis :
```powershell
git remote add origin https://github.com/VOTRE_COMPTE/mlops-hydrosouss.git
git push -u origin main
```
Onglet *Actions* : le workflow télécharge les données, rejoue `dvc repro` et applique `verifier_qualite.py`. Si le téléchargement automatique échoue depuis GitHub, notez l'erreur dans le rapport (cf. TP06, « Si ça coince »).

### Étape 9 — Conteneuriser et déployer (TP08)
`models\model.pkl` vient de `dvc repro`. **Vérifiez** que la version de scikit-learn de `requirements-api.txt` est celle de votre environnement :
```powershell
python -c "import sklearn; print(sklearn.__version__)"
python -c "import joblib, pandas as pd; m=joblib.load('models/model.pkl'); print(m.predict(pd.DataFrame([dict(zip(m.feature_names_in_, [25,10,0,0,0,0,0,0.4,0.2,0.1,1]))]))[0])"
docker build -t hydrosouss-api:1.0 .
docker run -d --name hydrosouss -p 8000:8000 hydrosouss-api:1.0
Invoke-RestMethod http://localhost:8000/health
$corps = '{"pluie_mm": [25,10,0,0,0,0,0], "debit_m3s": [0.4,0.2,0.1], "mois": 1}'
Invoke-RestMethod -Method Post -Uri http://localhost:8000/predict -ContentType "application/json" -Body $corps
```
La même prévision doit sortir hors conteneur, dans Docker, puis dans Kubernetes (cohérence, comme « Mme Benali » au TP08). Page de test : http://localhost:8000/docs.

Kubernetes (kind) :
```powershell
kind create cluster --name tp-mlops
kind load docker-image hydrosouss-api:1.0 --name tp-mlops
kubectl apply -f k8s/
kubectl get pods -w
kubectl port-forward service/hydrosouss-api 8080:80
kubectl scale deployment hydrosouss-api --replicas=4
kubectl run client --rm -i --restart=Never --image=hydrosouss-api:1.0 -- python api/client.py 10
kubectl delete pod NOM_D_UN_POD        # auto-réparation
```
Nettoyage : `kubectl delete -f k8s/` puis `kind delete cluster --name tp-mlops`.

*Facultatif (chapitre 7)* : partager l'image par un registre : `docker tag hydrosouss-api:1.0 monnom/hydrosouss-api:1.0` puis `docker push monnom/hydrosouss-api:1.0`.

## 5. Plan de présentation (15 min + 5 min de Q&A)

| Min | Contenu | Éléments à montrer |
|---|---|---|
| 2 | Contexte et problématique | Souss-Massa, stress hydrique, source data.gov.ma |
| 2 | Données | structure des XLSX, trous, `charger.py`, empreinte md5 DVC |
| 2 | Modèle et honnêteté des résultats | R², MAE, **comparaison à la persistance**, FLAML |
| 5 | Chaîne de déploiement | `dvc repro` partiel, registre + alias, workflow Prefect, CI rouge/verte, Docker, Kubernetes |
| 2 | Démo | `/docs`, `kubectl scale`, suppression d'un pod |
| 1 | Limites | une station, pas de lâchers de barrage, séries lacunaires |

Prévoyez une vidéo de secours pour la démo. Chaque membre doit pouvoir expliquer toute la chaîne.

## 6. Limites à annoncer

Une seule station et ses pluies locales ; débits très asymétriques (jours secs nombreux, crues rares) ; trous dans les séries ; lâchers de barrage et prélèvements absents des données ; modèle tabulaire avec retards, pas un modèle hydrologique. SHAP n'est pas une causalité et LIME peut être instable (TP07).
