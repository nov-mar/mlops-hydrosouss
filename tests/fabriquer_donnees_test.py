"""Fabrique de FAUSSES donnees (synthetiques) au format XLSX, pour verifier le code
avant d'avoir telecharge les vraies donnees de data.gov.ma.

ATTENTION : ces donnees ne representent aucune realite. Elles sont ecrites dans
data_test/raw (jamais dans data/raw) ; ne les utilisez pas pour le rendu.
Usage : python tests/fabriquer_donnees_test.py [--pluie-longue]
        puis : python src/charger.py data_test/raw data_test/hydro.csv
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

LONGUE = '--pluie-longue' in sys.argv
SORTIE = Path('data_test/raw')
(SORTIE / 'debit').mkdir(parents=True, exist_ok=True)
(SORTIE / 'pluie').mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
MOIS = ['SEPT', 'OCT', 'NOV', 'DEC', 'JANV', 'FEV', 'MARS', 'AVRIL', 'MAI', 'JUIN', 'JUIL', 'AOUT']
NUM = [9, 10, 11, 12, 1, 2, 3, 4, 5, 6, 7, 8]
PROBA = {9: .08, 10: .12, 11: .18, 12: .22, 1: .22, 2: .22, 3: .2, 4: .15, 5: .08, 6: .03, 7: .01, 8: .02}

dates = pd.date_range('2005-09-01', '2024-08-31')
pluie = pd.Series([rng.exponential(12) if rng.random() < PROBA[d.month] else 0.0 for d in dates],
                  index=dates).round(1)
debit, q = [], 0.05
for p in pluie.values:                     # reservoir lineaire simple + bruit
    q = 0.82 * q + 0.012 * p ** 1.15 + 0.004
    debit.append(round(q * float(rng.lognormal(0, 0.05)), 3))
debit = pd.Series(debit, index=dates)
debit[rng.random(len(dates)) < 0.01] = np.nan      # quelques trous


def ecrire_matrice(serie, chemin, annee, titre):
    """Annuaire : titre, ligne de mois, jours 1..31, puis ligne 'Moyenne'."""
    lignes = [[titre, None, None], ['JOUR'] + MOIS]
    for jour in range(1, 32):
        ligne = [jour]
        for m, a in zip(NUM, [annee] * 4 + [annee + 1] * 8):
            try:
                ligne.append(serie.get(pd.Timestamp(a, m, jour), np.nan))
            except ValueError:
                ligne.append(None)
        lignes.append(ligne)
    lignes.append(['Moyenne'] + [round(float(np.nanmean([l[i] for l in lignes[2:]
                                                         if l[i] is not None])), 3) for i in range(1, 13)])
    pd.DataFrame(lignes).to_excel(chemin, header=False, index=False)


for annee in range(2005, 2024):
    h = f'{annee}-{annee + 1}'
    deb = debit[f'{annee}-09-01':f'{annee + 1}-08-31']
    ecrire_matrice(deb, SORTIE / 'debit' / f'DEBITS MOYENS JOURNALIERS_Talaint _ {h}.xlsx', annee,
                   f'STATION TALAINT - ANNEE {h}')
    if annee >= 2007 and not LONGUE:
        pl = pluie[f'{annee}-09-01':f'{annee + 1}-08-31']
        ecrire_matrice(pl, SORTIE / 'pluie' / f'Pluie journaliere Talaint {h}.xlsx', annee,
                       f'PLUIES - ANNEE {h}')
if LONGUE:
    p = pluie['2007-09-01':]
    pd.DataFrame({'Date': p.index, 'Pluie (mm)': p.values}).to_excel(
        SORTIE / 'pluie' / 'Pluie journaliere Talaint 2007-2024.xlsx', index=False)
print('fausses donnees ecrites dans', SORTIE)
