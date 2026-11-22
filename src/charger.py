"""Lit les XLSX de data.gov.ma (debit et pluie) et ecrit data/hydro.csv.

Sortie : une ligne par jour avec les colonnes  date, pluie_mm, debit_m3s
(uniquement les jours presents dans les DEUX series).

Deux mises en page de fichier sont reconnues :
  - "matrice" : annuaire hydrologique, un fichier par annee hydrologique
                (lignes = jours 1..31, colonnes = mois de septembre a aout) ;
  - "longue"  : une colonne de dates et une colonne de valeurs.
Si votre fichier a une autre forme, lancez d'abord src/inspecter_donnees.py puis
adaptez UNIQUEMENT ce fichier : tout le reste du projet lit data/hydro.csv.

Usage : python src/charger.py [racine] [sortie]    (defauts : params.yaml, data/hydro.csv)
"""
import re
import sys
import unicodedata
from pathlib import Path
import pandas as pd
import yaml

MOIS = {  # annee hydrologique : septembre -> aout
    'sep': 9, 'sept': 9, 'septembre': 9, 'oct': 10, 'octobre': 10,
    'nov': 11, 'novembre': 11, 'dec': 12, 'decembre': 12,
    'jan': 1, 'janv': 1, 'janvier': 1, 'fev': 2, 'fevr': 2, 'fevrier': 2,
    'mar': 3, 'mars': 3, 'avr': 4, 'avril': 4, 'mai': 5, 'juin': 6,
    'juil': 7, 'juillet': 7, 'aou': 8, 'aout': 8,
}


def norm(x):
    """'Sept.' -> 'sept' ; 'Dec' -> 'dec' (sans accent, sans ponctuation)."""
    s = unicodedata.normalize('NFKD', str(x)).encode('ascii', 'ignore').decode().lower()
    return re.sub(r'[^a-z]', '', s)


def annee_de_depart(nom, brut):
    """Annee de debut de l'annee hydrologique : '2005-2006' -> 2005."""
    motif = r'((?:19|20)\d{2})\s*[-_/]\s*(?:19|20)?\d{2}'
    m = re.search(motif, nom)
    if m:
        return int(m.group(1))
    for v in brut.head(12).to_numpy().ravel():       # sinon, on cherche dans les premieres lignes
        m = re.search(motif, str(v))
        if m:
            return int(m.group(1))
    return None


def lire_matrice(brut, nom):
    """Jours en lignes, mois en colonnes (annuaire hydrologique)."""
    for i in range(min(len(brut), 30)):               # ligne d'en-tete : >= 6 noms de mois
        cols = {j: MOIS[norm(v)] for j, v in brut.iloc[i].items()
                if isinstance(v, str) and norm(v) in MOIS}
        if len(cols) >= 6:
            break
    else:
        return None
    annee = annee_de_depart(nom, brut)
    c_jour = min(cols) - 1
    if annee is None or c_jour < 0:
        return None
    lignes = []
    for k in range(i + 1, len(brut)):
        jour = pd.to_numeric(brut.iat[k, c_jour], errors='coerce')
        if pd.isna(jour) or jour != int(jour) or not 1 <= int(jour) <= 31:
            continue                                   # lignes Moyenne / Total / vides
        for j, mois in cols.items():
            v = pd.to_numeric(brut.iat[k, j], errors='coerce')
            try:
                date = pd.Timestamp(annee if mois >= 9 else annee + 1, mois, int(jour))
            except ValueError:
                continue                               # 30 fevrier, 31 novembre...
            lignes.append((date, v if (pd.notna(v) and v >= 0) else float('nan')))
    return pd.DataFrame(lignes, columns=['date', 'valeur']) if lignes else None


def lire_longue(brut):
    """Une colonne de dates + une colonne de valeurs."""
    for c in brut.columns:
        col = brut[c]
        if pd.api.types.is_datetime64_any_dtype(col):
            dates = col
        elif col.dtype == object:
            dates = pd.to_datetime(col, errors='coerce', dayfirst=True)
        else:
            continue
        if dates.notna().sum() < 28:
            continue
        for v in brut.columns:
            if v == c:
                continue
            val = pd.to_numeric(brut[v], errors='coerce')
            if val.notna().mean() > 0.5:
                d = pd.DataFrame({'date': dates, 'valeur': val}).dropna(subset=['date'])
                d.loc[d['valeur'] < 0, 'valeur'] = float('nan')
                return d
    return None


def lire_dossier(dossier):
    morceaux, echecs = [], []
    for f in sorted(Path(dossier).glob('*.xlsx')):
        if f.name.startswith('~$'):
            continue
        for _, brut in pd.read_excel(f, sheet_name=None, header=None).items():
            d = lire_matrice(brut, f.name)
            if d is None:
                d = lire_longue(brut)
            if d is not None:
                morceaux.append(d)
                break
        else:
            echecs.append(f.name)
    if echecs:
        print(f'ATTENTION {dossier} : {len(echecs)} fichier(s) non reconnus :', echecs[:5])
    if not morceaux:
        raise SystemExit(f'Aucun fichier lisible dans {dossier}. Lancez : '
                         'python src/inspecter_donnees.py puis adaptez src/charger.py.')
    d = pd.concat(morceaux).drop_duplicates('date', keep='last')
    return d.sort_values('date').set_index('date')['valeur']


if __name__ == '__main__':
    p = yaml.safe_load(open('params.yaml', encoding='utf-8'))['donnees']
    racine = Path(sys.argv[1] if len(sys.argv) > 1 else p['racine'])
    sortie = Path(sys.argv[2] if len(sys.argv) > 2 else 'data/hydro.csv')
    debit = lire_dossier(racine / 'debit').rename('debit_m3s')
    pluie = lire_dossier(racine / 'pluie').rename('pluie_mm')
    df = pd.concat([pluie, debit], axis=1, join='inner').reset_index()
    if df.empty:
        raise SystemExit('Aucun jour commun entre la pluie et le debit : verifiez les dates.')
    sortie.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(sortie, index=False)
    print(f'debit : {len(debit)} jours ({debit.index.min().date()} -> {debit.index.max().date()})')
    print(f'pluie : {len(pluie)} jours ({pluie.index.min().date()} -> {pluie.index.max().date()})')
    print(f'jours communs : {len(df)} | valeurs manquantes :',
          df[['pluie_mm', 'debit_m3s']].isna().sum().to_dict())
    print(f'{sortie} ecrit')
