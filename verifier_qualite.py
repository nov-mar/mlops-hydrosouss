import sys
import json
import yaml

with open('reports/metrics.json', encoding='utf-8') as f:
    r2 = json.load(f)['r2']
with open('params.yaml', encoding='utf-8') as f:
    seuil = yaml.safe_load(f)['validation']['seuil_r2']

print(f'R2 = {r2} | seuil = {seuil}')
if r2 < seuil:
    print('ECHEC : modele refuse')
    sys.exit(1)                  # code 1 = etape rouge dans GitHub Actions
print('OK : modele accepte')
