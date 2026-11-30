# Model Card - hydro-rf (version servie par l'alias production)

## Modele
Nom et version dans le registre MLflow : hydro-rf, version 1
Famille et reglages : foret aleatoire (regression), 300 arbres, profondeur 12
Run d'origine (MLflow) : ef12670dd1454c60b9ee942fa8b78c9a

## Objectif et usage prevu
Prevoir le debit moyen journalier de demain a la station de Talaint (bassin de Souss-Massa)
a partir de la pluie des 7 derniers jours, des 3 derniers debits et du mois.
Usage : aide a l'anticipation des crues et des periodes sans ecoulement.

## Usages exclus
Alerte de crue officielle ou decision de securite civile sans validation humaine ;
extrapolation a une autre station ; prevision a plus d'un jour.

## Donnees
Source : Portail Open Data Maroc (data.gov.ma), Agence du Bassin Hydraulique de Souss Massa, licence ODbL.
Jeux : debit moyen journalier (Talaint) et pluie journaliere (Talaint).
Empreinte (tag donnees_md5) : fe1935e9190a9957cddb05ec62b27954.dir ; jours utilises : 3348, dont 2 097 exploitables
Origine : mesures reelles publiees par l'agence de bassin.

## Performances (jeu de test chronologique = dernieres annees)
R2 : 0.3406   MAE : 0.0067 m3/s   RMSE : 0.0763 m3/s
Reference "persistance" (demain = aujourd'hui) : R2 0.6086   MAE 0.0046 m3/s

## Methodes d'explicabilite
Globale : importance par permutation et SHAP (TreeExplainer, 400 jours de test).
Locale : SHAP (jour de crue et jour sec) et LIME (stabilite testee sur 5 graines).
Variables les plus influentes (SHAP global) : debit_j0, pluie_j6, pluie_j0

## Comparaison avec un modele interpretable
L'approche la plus simple, la persistance (demain = aujourd'hui), obtient R² 0,61 et fait mieux que la forêt (0,34).

## Limites et risques connus
Une seule station ; debits tres asymetriques (beaucoup de jours secs, rares crues) ;
trous dans les series ; les pluies d'une seule station ne decrivent pas tout le bassin ;
lachers de barrage et prelevements absents des donnees. SHAP n'est pas une causalite ; LIME peut etre instable.
Le modèle ne bat pas la persistance (R² 0,34 contre 0,61) et sous-estime les crues : c'est un modèle de démonstration.

## Recommandations d'utilisation et de surveillance
Comparer regulierement a la persistance ; reentrainer quand de nouvelles annees sont publiees ;
toute baisse du R2 sous le seuil de params.yaml bloque l'enregistrement (workflow Prefect, CI).

## Tracabilite
Run des explications (experience hydrosouss-explicabilite) : cde4b6f95f324239a0275ac2b07f3634
Auteurs : Omar El Amrani, Soufiane Belgourch, Najlae Bouziane   Date : 1/12/2026   Prochaine revue : à la publication de nouvelles années de données.