"""Etape 1 du pipeline : construire les variables et decouper dans le temps.

Entree  : data/hydro.csv (date, pluie_mm, debit_m3s)
Sorties : data/prepare/train.csv et data/prepare/test.csv
Cible   : debit_demain = debit du jour suivant.
Le decoupage est CHRONOLOGIQUE (les dernieres annees servent au test) : on ne
melange pas les jours, sinon le modele verrait le futur pendant l'apprentissage.
"""
import os
import yaml
import pandas as pd

p = yaml.safe_load(open('params.yaml', encoding='utf-8'))['preparation']
df = pd.read_csv('data/hydro.csv', parse_dates=['date']).set_index('date')
df = df.asfreq('D')                                   # un jour = une ligne (les trous deviennent NaN)

X = pd.DataFrame(index=df.index)
for i in range(p['lags_pluie']):                      # pluie_j0 = pluie du jour, pluie_j1 = veille...
    X[f'pluie_j{i}'] = df['pluie_mm'].shift(i)
for i in range(p['lags_debit']):
    X[f'debit_j{i}'] = df['debit_m3s'].shift(i)
X['mois'] = X.index.month
X['debit_demain'] = df['debit_m3s'].shift(-1)         # ce que l'on veut predire
X = X.dropna()                                        # on retire les jours avec une valeur manquante

coupure = int(len(X) * (1 - p['test_size']))
train, test = X.iloc[:coupure], X.iloc[coupure:]
os.makedirs('data/prepare', exist_ok=True)
train.to_csv('data/prepare/train.csv')
test.to_csv('data/prepare/test.csv')
print('preparation :', len(train), 'lignes train /', len(test), 'lignes test')
print('train :', train.index.min().date(), '->', train.index.max().date(),
      '| test :', test.index.min().date(), '->', test.index.max().date())
