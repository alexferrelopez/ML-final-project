"""Inspect the official 30-minute XEMA source and key variable codes."""
import requests

base = 'https://analisi.transparenciacatalunya.cat'
info = requests.get(f'{base}/api/views/nzvn-apee.json', timeout=60)
info.raise_for_status()
for col in info.json().get('columns', []):
    print(col.get('fieldName'), '-', col.get('description', ''), flush=True)
meta = requests.get(f'{base}/resource/4fb2-n3yi.json', params={'$limit': 1000}, timeout=60)
meta.raise_for_status()
for row in meta.json():
    text = ' '.join(str(v) for v in row.values()).lower()
    if any(x in text for x in ('temperatura', 'humitat relativa', 'velocitat del vent', 'ratxa màxima')):
        print(row, flush=True)
