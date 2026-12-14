"""Inspect official XEMA daily dataset fields and reading-status metadata."""
import requests

base = 'https://analisi.transparenciacatalunya.cat'
info = requests.get(f'{base}/api/views/7bvh-jvq2.json', timeout=60)
info.raise_for_status()
print('Fields:')
for col in info.json().get('columns', []):
    print(col.get('fieldName'), '-', col.get('name'), '-', col.get('description', ''), flush=True)
sample = requests.get(f'{base}/resource/7bvh-jvq2.json', params={'$limit': 1}, timeout=60)
sample.raise_for_status()
print('Example field names:', list(sample.json()[0]), flush=True)
statuses = requests.get(f'{base}/resource/7bvh-jvq2.json', params={
    '$select': 'estat,count(*) as n', '$where': "data_lectura >= '2011-01-01' AND data_lectura < '2025-01-01'",
    '$group': 'estat', '$limit': 100}, timeout=180)
statuses.raise_for_status()
print('Status distribution:', statuses.json(), flush=True)
