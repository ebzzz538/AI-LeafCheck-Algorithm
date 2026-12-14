import csv
import hashlib
import json
from pathlib import Path

R = Path(__file__).parent
CLASSES = ['Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___healthy']


def group(p, m):
    a = Path(p).name.replace('_final_masked', '').split('___')[-1].split('copy')[0]
    a = a.rsplit('.', 1)[0].lower().strip()
    v = m.get(a, [])
    b = [s for s in v if Path(p).parent.name in s]
    if len(b) == 1:
        return b[0], 'mapped'
    if len(v) == 1:
        return v[0], 'mapped'
    return Path(p).parent.name + '::fallback::' + a, 'fallback'


def main():
    m = json.loads((R / 'data/map.json').read_text())
    rows = []
    test_paths = (R / 'data/test.txt').read_text().splitlines()
    test_groups = {group(p, m)[0] for p in test_paths if Path(p).parent.name in CLASSES}
    excluded = 0
    for source, targets in [('train', [('validation', 100), ('train', 300)]), ('test', [('test', 100)])]:
        paths = (R / f'data/{source}.txt').read_text().splitlines()
        for c in CLASSES:
            groups = {}
            for p in paths:
                if Path(p).parent.name != c:
                    continue
                g, how = group(p, m)
                if source == 'train' and g in test_groups:
                    excluded += 1
                    continue
                groups.setdefault(g, []).append((p, how))
            keys = sorted(groups, key=lambda g: hashlib.sha256(('leafcheck-42:' + g).encode()).hexdigest())
            i = 0
            for split, n in targets:
                chosen = []
                while len(chosen) < n and i < len(keys):
                    g = keys[i]
                    chosen.extend((p, how, g) for p, how in groups[g])
                    i += 1
                for p, how, g in chosen:
                    rows.append({'path': p, 'label': c, 'split': split, 'leaf_group': g, 'group_source': how, 'official_split': source})
    seen = {}
    for row in rows:
        g = row['leaf_group']
        if g in seen and seen[g] != row['split']:
            raise ValueError('Leaf group crosses partitions: ' + g)
        seen[g] = row['split']
    with (R / 'data/selection.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (R / 'data/download_queue.json').write_text(json.dumps(rows))
    (R / 'data/selection_audit.json').write_text(json.dumps({'excluded_training_images_with_test_group': excluded, 'grouping': 'Author leaf map; normalized image identifier when unavailable. Conservative exclusion of any training group appearing in official test list.'}, indent=2))
    print(json.dumps({'images': len(rows), 'counts': {s: {c: sum(r['split'] == s and r['label'] == c for r in rows) for c in CLASSES} for s in ['train', 'validation', 'test']}, 'fallbacks': sum(r['group_source'] == 'fallback' for r in rows)}, indent=2))


if __name__ == '__main__':
    main()
