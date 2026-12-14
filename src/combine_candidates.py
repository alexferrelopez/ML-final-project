"""Combine existing and additional candidate matches and their cover measurements.

Run: python src/combine_candidates.py OLD_MATCHES NEW_MATCHES OLD_COVER NEW_COVER OUTPUT_DIR
"""
import sys
from pathlib import Path
import pandas as pd

matches = pd.concat([pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])], ignore_index=True)
cover = pd.concat([pd.read_csv(sys.argv[3]), pd.read_csv(sys.argv[4])], ignore_index=True)
assert matches.id_incendi.is_unique and cover.id_incendi.is_unique
assert set(matches.id_incendi) == set(cover.id_incendi)
out = Path(sys.argv[5])
out.mkdir(parents=True, exist_ok=True)
matches.to_csv(out / 'combined_matches.csv', index=False)
cover.to_csv(out / 'combined_cover.csv', index=False)
print('Combined matches:', len(matches), 'large fires:', int(matches.incendi_gran.sum()))
