import csv
import hashlib
import json
import platform
import time
from pathlib import Path
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, log_loss
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from core import R, LABELS, Vision, load_image, baseline_features, quality, probabilities, predict
from prepare_data import CLASSES


def metrics(y, p):
    pred = p.argmax(axis=1)
    return {'accuracy': float(accuracy_score(y, pred)), 'macro_f1': float(f1_score(y, pred, average='macro')), 'log_loss': float(log_loss(y, p, labels=[0, 1, 2])), 'confusion_matrix': confusion_matrix(y, pred, labels=[0, 1, 2]).tolist(), 'classification_report': classification_report(y, pred, target_names=LABELS, output_dict=True, zero_division=0)}


def selective(y, p, threshold, good):
    accept = (p.max(axis=1) >= threshold) & np.asarray(good)
    return {'accepted': int(accept.sum()), 'total': len(y), 'coverage': float(accept.mean()), 'accepted_accuracy': float(accuracy_score(y[accept], p[accept].argmax(axis=1))) if accept.any() else None, 'retake_count': int((~np.asarray(good)).sum())}


def main():
    start = time.time()
    (R / 'results').mkdir(exist_ok=True)
    rows = list(csv.DictReader((R / 'data/selection.csv').open(encoding='utf-8')))
    rows.sort(key=lambda a: {'test': 0, 'validation': 1, 'train': 2}[a['split']])
    seen, clean, dropped = {}, [], []
    for row in rows:
        p = R / 'data/images' / row['label'] / Path(row['path']).name
        im = load_image(p)
        row['sha256'] = hashlib.sha256(p.read_bytes()).hexdigest()
        row['pixel_sha256'] = hashlib.sha256(im.tobytes() + str(im.size).encode()).hexdigest()
        if row['pixel_sha256'] in seen:
            dropped.append(row)
            continue
        seen[row['pixel_sha256']] = row['split']
        row['file'] = str(p.relative_to(R)).replace('\\', '/')
        clean.append(row)
    rows = sorted(clean, key=lambda a: (a['split'], a['label'], a['path']))
    with (R / 'data/manifest.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    audit = {'decoded_duplicates_removed': len(dropped), 'cross_split_leaf_group_overlap': 0, 'images': len(rows), 'mapped_groups': sum(r['group_source'] == 'mapped' for r in rows), 'fallback_groups': sum(r['group_source'] == 'fallback' for r in rows), 'limitations': 'Fallback grouping cannot guarantee biological leaf independence when metadata is missing.'}
    for a, b in [('train', 'test'), ('train', 'validation'), ('validation', 'test')]:
        overlap = {r['leaf_group'] for r in rows if r['split'] == a} & {r['leaf_group'] for r in rows if r['split'] == b}
        assert not overlap, overlap
    vision = Vision()
    cache = R / 'data/features.npz'
    signature = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    if cache.exists() and str(np.load(cache)['signature']) == signature:
        d = np.load(cache)
        x, xb = d['x'], d['xb']
    else:
        x, xb = [], []
        for i, row in enumerate(rows):
            im = load_image(R / row['file'])
            x.append(vision.extract(im))
            xb.append(baseline_features(im))
            if (i + 1) % 100 == 0:
                print('Features', i + 1, '/', len(rows), flush=True)
        x, xb = np.asarray(x), np.asarray(xb)
        np.savez_compressed(cache, x=x, xb=xb, signature=signature)
    y = np.asarray([CLASSES.index(r['label']) for r in rows])
    masks = {s: np.asarray([r['split'] == s for r in rows]) for s in ['train', 'validation', 'test']}
    tr, va, te = (masks[s] for s in ['train', 'validation', 'test'])
    candidates = []
    for c in [.01, .1, 1, 10]:
        pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=42))
        pipe.fit(x[tr], y[tr])
        f = f1_score(y[va], pipe.predict(x[va]), average='macro')
        candidates.append((f, c, pipe))
    best = max(candidates, key=lambda a: (a[0], -a[1]))
    clf = best[2]
    zv = clf.decision_function(x[va])
    fit = minimize_scalar(lambda t: log_loss(y[va], softmax(zv / t, axis=1), labels=[0, 1, 2]), bounds=(.25, 5), method='bounded')
    temp = float(fit.x)
    pv = softmax(zv / temp, axis=1)
    vgood = np.asarray([quality(load_image(R / r['file']))['passed'] for r in rows if r['split'] == 'validation'])
    threshold = 1.01
    for t in np.arange(.5, .951, .01):
        accept = (pv.max(axis=1) >= t) & vgood
        if accept.sum() >= 30 and accuracy_score(y[va][accept], pv[accept].argmax(axis=1)) >= .95:
            threshold = float(t)
            break
    model = {'mean': clf[0].mean_, 'scale': clf[0].scale_, 'coef': clf[1].coef_, 'intercept': clf[1].intercept_, 'temperature': np.asarray(temp), 'threshold': np.asarray(threshold)}
    np.savez_compressed(R / 'models/classifier.npz', **model)
    base = RandomForestClassifier(n_estimators=250, min_samples_leaf=2, max_features='sqrt', random_state=42, n_jobs=2)
    base.fit(xb[tr], y[tr])
    pb = base.predict_proba(xb[te])
    pt = probabilities(model, x[te])
    testrows = [r for r in rows if r['split'] == 'test']
    good = [quality(load_image(R / r['file']))['passed'] for r in testrows]
    report = {'dataset': {'name': 'PlantVillage selected tomato subset', 'counts': {s: {LABELS[k]: int(((y == k) & masks[s]).sum()) for k in range(3)} for s in masks}, 'audit': audit}, 'method': {'backbone': 'ImageNet-pretrained frozen MobileNetV2', 'feature_count': 1280, 'head': 'standardized multinomial logistic regression', 'selected_C': best[1], 'validation_candidates': [{'C': c, 'macro_f1': float(f)} for f, c, p in candidates], 'temperature': temp, 'accept_threshold': threshold, 'threshold_rule': 'Lowest grid threshold .50-.95 with at least 30 accepted validation photos and empirical accepted accuracy >= .95, after quality filtering. Uses same validation set as model selection and temperature fitting; may be optimistic.'}, 'baseline': metrics(y[te], pb), 'deep_transfer': metrics(y[te], pt), 'validation_selective': selective(y[va], pv, threshold, vgood), 'test_selective': selective(y[te], pt, threshold, good), 'robustness': {}, 'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'seed': 42}}
    transforms = {'dim_55pct': lambda im: ImageEnhance.Brightness(im).enhance(.55), 'bright_145pct': lambda im: ImageEnhance.Brightness(im).enhance(1.45), 'blur_radius_2': lambda im: im.filter(ImageFilter.GaussianBlur(2))}
    for name, transform in transforms.items():
        xx, gg = [], []
        for r in testrows:
            im = transform(load_image(R / r['file']))
            xx.append(vision.extract(im))
            gg.append(quality(im)['passed'])
        p = probabilities(model, np.asarray(xx))
        report['robustness'][name] = {**metrics(y[te], p), 'selective': selective(y[te], p, threshold, gg)}
        print('Stress test', name, report['robustness'][name]['accuracy'], flush=True)
    with (R / 'results/test_predictions.csv').open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['file', 'true', 'prediction', 'score', 'quality_passed', 'accepted', 'p_early', 'p_late', 'p_healthy'])
        for r, yi, p, q in zip(testrows, y[te], pt, good):
            w.writerow([r['file'], LABELS[yi], LABELS[p.argmax()], float(p.max()), q, bool(q and p.max() >= threshold), *p.tolist()])
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, key, title in zip(axes, ['baseline', 'deep_transfer'], ['Color + texture baseline', 'MobileNetV2 transfer learning']):
        cm = np.asarray(report[key]['confusion_matrix'])
        ax.imshow(cm, cmap='Greens')
        ax.set(xticks=range(3), yticks=range(3), xticklabels=LABELS, yticklabels=LABELS, xlabel='Predicted', ylabel='Actual', title=title)
        ax.tick_params(axis='x', rotation=20)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color='white' if cm[i, j] > cm.max() / 2 else 'black')
    fig.tight_layout()
    fig.savefig(R / 'results/confusion_matrix.png', dpi=160)
    plt.close(fig)
    names = ['Clean', 'Dim', 'Bright', 'Blur']
    vals = [report['deep_transfer']['accuracy']] + [report['robustness'][k]['accuracy'] for k in transforms]
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(names, np.asarray(vals) * 100, color=['#145c45', '#4d8d6d', '#72a185', '#a6c5b1'])
    ax.set(ylim=(0, 110), ylabel='Test accuracy (%)', title='Synthetic photo-condition stress tests')
    ax.bar_label(bars, fmt='%.1f%%')
    fig.tight_layout()
    fig.savefig(R / 'results/robustness.png', dpi=160)
    plt.close(fig)
    from core import explain
    fig, axes = plt.subplots(2, 3, figsize=(9, 6))
    for k in range(3):
        i = next(i for i, r in enumerate(testrows) if CLASSES.index(r['label']) == k and pt[i].argmax() == k and good[i])
        im = load_image(R / testrows[i]['file'])
        overlay = explain(vision, model, im, k)
        axes[0, k].imshow(im)
        axes[0, k].set_title(LABELS[k])
        axes[1, k].imshow(overlay)
        axes[1, k].set_title('Occlusion sensitivity')
    for ax in axes.flat:
        ax.axis('off')
    fig.tight_layout()
    fig.savefig(R / 'results/explanations.png', dpi=150)
    plt.close(fig)
    report['runtime_seconds'] = round(time.time() - start, 1)
    (R / 'results/metrics.json').write_text(json.dumps(report, indent=2))
    vision.close()
    print(json.dumps({k: report[k] for k in ['deep_transfer', 'test_selective', 'runtime_seconds']}, indent=2), flush=True)


if __name__ == '__main__':
    main()
