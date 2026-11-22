# Comparatif des approches - HydroSouss (a completer avec VOS mesures, comme aux TP04 et TP05)

Jeu de test commun : les dernieres annees de la chronologie (params.yaml : preparation.test_size).

| Approche | R2 test | MAE (m3/s) | Temps machine | Temps humain | Explicabilite | Export |
|---------------------|---------|------------|---------------|--------------|---------------|--------|
| Persistance (J+1 = J) | ... | ... | 0 | 0 | Maximale | - |
| Foret manuelle (300/12) | ... | ... | ... | ... | Moyenne/Bonne (SHAP, LIME) | MLflow |
| FLAML (budget ... s) | ... | ... | ... | ... | Moyenne/Basse | MLflow (cloudpickle) |

Sources des chiffres : reports/metrics.json (persistance et foret), sortie de src/automl.py (FLAML).

## Decision (5 lignes) : quel modele mettre en production, et pourquoi ?
