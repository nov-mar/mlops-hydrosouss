"""Explicabilite du modele servi par l'alias production (TP07, adapte a la regression).

Charge hydro-rf@production depuis le registre MLflow, puis produit dans reports/xai/ :
  - importance par permutation (perte de R2 quand une colonne est melangee) ;
  - SHAP global (beeswarm + importance moyenne) ;
  - SHAP local pour un jour de crue et un jour sec (waterfall, avec verification
    base + somme des contributions = prediction) ;
  - LIME sur le jour de crue, avec test de stabilite sur 5 graines.
Prerequis : serveur MLflow lance, modele promu (python src/promouvoir.py hydro-rf).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.inspection import permutation_importance

mlflow.set_tracking_uri('http://127.0.0.1:5000')
m = mlflow.sklearn.load_model('models:/hydro-rf@production')
train = pd.read_csv('data/prepare/train.csv', index_col='date')
test = pd.read_csv('data/prepare/test.csv', index_col='date')
Xtr, Xte, yte = train.drop(columns='debit_demain'), test.drop(columns='debit_demain'), test['debit_demain']
out = Path('reports/xai'); out.mkdir(parents=True, exist_ok=True)

# 1. importance par permutation, comparee a l'importance MDI de la foret
r = permutation_importance(m, Xte, yte, scoring='r2', n_repeats=10, random_state=0)
t = pd.DataFrame({'MDI (foret)': m.feature_importances_, 'permutation': r.importances_mean,
                  'ecart-type': r.importances_std}, index=Xte.columns).round(3)
t = t.sort_values('permutation', ascending=False)
print(t.to_string()); t.to_json(out / 'importance.json')
t['permutation'].plot.barh(xerr=t['ecart-type'], color='#4592EF')
plt.xlabel('perte de R2 quand la colonne est melangee'); plt.gca().invert_yaxis()
plt.tight_layout(); plt.savefig(out / 'permutation.png', dpi=120); plt.close('all')

# 2. SHAP global sur 400 jours de test
ex = shap.TreeExplainer(m)
Xs = Xte.sample(min(400, len(Xte)), random_state=0)
sv = ex(Xs)
imp = pd.Series(np.abs(sv.values).mean(0), index=Xs.columns).sort_values(ascending=False)
print('valeur de base SHAP :', round(float(np.ravel(sv.base_values)[0]), 4))
print(imp.round(4).to_string()); imp.round(4).to_json(out / 'shap_importance.json')
shap.plots.beeswarm(sv, show=False)
plt.tight_layout(); plt.savefig(out / 'shap_global.png', dpi=120); plt.close('all')

# 3. SHAP local : jour de crue (debit de demain maximal) et jour sec (minimal)
cas = {'crue': Xte.loc[[yte.idxmax()]], 'sec': Xte.loc[[yte.idxmin()]]}
for nom, x in cas.items():
    e = ex(x)[0]
    pred = float(m.predict(x)[0])
    print(f'--- {nom} ({x.index[0]}) : prevision {pred:.3f} m3/s | observe demain {yte.loc[x.index[0]]:.3f}')
    for col, c in sorted(zip(x.columns, e.values), key=lambda z: -abs(z[1]))[:5]:
        print(f'  {col:11s} {c:+.4f}')
    print('  base + somme :', round(float(e.base_values + e.values.sum()), 4), '| prediction :', round(pred, 4))
    shap.plots.waterfall(e, show=False)
    plt.tight_layout(); plt.savefig(out / f'shap_{nom}.png', dpi=120); plt.close('all')

# 4. LIME sur le jour de crue + stabilite (5 graines)
x0 = cas['crue'].values[0]
def lime(graine, n):
    le = LimeTabularExplainer(Xtr.values, feature_names=list(Xtr.columns), mode='regression',
                              random_state=graine)
    return le.explain_instance(x0, m.predict, num_features=4, num_samples=n)
e = lime(0, 2000)
print('LIME (graine 0, 2000 voisins) :', [(k, round(v, 3)) for k, v in e.as_list()])
e.save_to_file(out / 'lime_crue.html')
stab = {}
for n in [500, 2000]:
    stab[n] = [dict(lime(g, n).as_list()) for g in range(5)]
    tops = [max(d, key=lambda k: abs(d[k])) for d in stab[n]]
    print(f'{n} voisins : variable dominante par graine ->', tops)
json.dump({str(n): [{k: round(v, 4) for k, v in d.items()} for d in L] for n, L in stab.items()},
          open(out / 'lime_stabilite.json', 'w'), indent=2)
print('explications ecrites dans', out)
