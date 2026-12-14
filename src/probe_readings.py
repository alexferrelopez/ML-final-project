"""Probe a small station/time range from the public 30-minute weather dataset."""
import requests

url = 'https://analisi.transparenciacatalunya.cat/resource/nzvn-apee.json'
params = {'$select': 'codi_estacio,codi_variable,data_lectura,valor_lectura,codi_estat,codi_base',
          '$where': "codi_estacio='W6' AND data_lectura >= '2011-01-11T08:00:00' AND "
                    "data_lectura < '2011-01-11T10:00:00' AND codi_variable in ('30','32','33','46','50','56')",
          '$limit': 1000}
r = requests.get(url, params=params, timeout=120)
print('status:', r.status_code, 'preview:', r.text[:3000], flush=True)
r.raise_for_status()
