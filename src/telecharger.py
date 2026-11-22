"""Telecharge les fichiers XLSX des deux jeux de donnees de data.gov.ma (station Talaint).

Source : Portail Open Data Maroc (data.gov.ma), Agence du Bassin Hydraulique de
Souss Massa, licence ODbL. Le portail est un CKAN : l'API package_show liste les
ressources de chaque jeu de donnees.
Usage : python src/telecharger.py [dossier]      (defaut : data/raw)
"""
import re
import sys
from pathlib import Path
import requests

API = 'https://data.gov.ma/data/api/3/action/package_show'
JEUX = {   # sous-dossier -> identifiant (slug) du jeu de donnees sur data.gov.ma
    'debit': 'debit-moyen-journalier-de-la-station-talaint-1993-2024',
    'pluie': 'pluie-journaliere-de-la-station-talaint-2007-2024',
}
racine = Path(sys.argv[1] if len(sys.argv) > 1 else 'data/raw')

for sous, slug in JEUX.items():
    dossier = racine / sous
    dossier.mkdir(parents=True, exist_ok=True)
    r = requests.get(API, params={'id': slug}, timeout=60)
    r.raise_for_status()
    ressources = r.json()['result']['resources']
    xlsx = [x for x in ressources if str(x.get('format', '')).upper() == 'XLSX']
    print(f'{slug} : {len(xlsx)} fichier(s) XLSX sur {len(ressources)} ressource(s)')
    for x in xlsx:
        nom = re.sub(r'[^A-Za-z0-9._ -]', '_', x['name'])      # nom de fichier sans surprise
        if not nom.lower().endswith('.xlsx'):
            nom += '.xlsx'
        cible = dossier / nom
        if cible.exists():
            continue                                           # deja telecharge
        contenu = requests.get(x['url'], timeout=120)
        contenu.raise_for_status()
        cible.write_bytes(contenu.content)
        print('  telecharge :', cible.name)
print('termine. Lancez maintenant : python src/inspecter_donnees.py')
