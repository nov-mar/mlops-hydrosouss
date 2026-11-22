"""Affiche la structure des fichiers XLSX telecharges depuis data.gov.ma.

A lancer AVANT tout le reste : on regarde les donnees avant de les utiliser.
Usage : python src/inspecter_donnees.py [dossier]      (defaut : data/raw)
"""
import sys
from pathlib import Path
import pandas as pd

racine = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/raw')
for sous in ['debit', 'pluie']:
    fichiers = sorted((racine / sous).glob('*.xlsx'))
    print(f'=== {racine / sous} : {len(fichiers)} fichier(s) XLSX')
    for f in fichiers[:2]:                         # on montre les 2 premiers fichiers
        feuilles = pd.read_excel(f, sheet_name=None, header=None)
        for nom, d in feuilles.items():
            print(f'--- {f.name} | feuille "{nom}" | {d.shape[0]} lignes x {d.shape[1]} colonnes')
            print(d.head(8).to_string(max_cols=14, max_colwidth=12))
            print('   ...')
            print(d.tail(4).to_string(max_cols=14, max_colwidth=12))
    if len(fichiers) > 2:
        print(f'(+ {len(fichiers) - 2} autres fichiers non affiches)')
