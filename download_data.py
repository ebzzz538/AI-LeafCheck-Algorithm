import csv
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import quote
import requests

R = Path(__file__).parent


def main():
    commit = (R / 'data/source_commit.txt').read_text().strip()
    rows = list(csv.DictReader((R / 'data/selection.csv').open(encoding='utf-8')))
    def get(row):
        p = R / 'data/images' / row['label'] / Path(row['path']).name
        if p.exists():
            return
        url = f'https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/{commit}/' + quote(row['path'], safe='/')
        p.parent.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                p.write_bytes(r.content)
                return
            except requests.RequestException:
                if i == 2:
                    raise
                time.sleep(i + 1)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(get, rows))
    print('Selected images available:', len(rows))
    manifest = R / 'data/manifest.csv'
    if manifest.exists():
        for row in csv.DictReader(manifest.open(encoding='utf-8')):
            p = R / row['file']
            if hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('Image checksum mismatch: ' + row['file'])
        print('All retained image checksums match.')


if __name__ == '__main__':
    main()
