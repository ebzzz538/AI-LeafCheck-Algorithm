import base64
import csv
import hashlib
import io
import json
from email.message import Message
import numpy as np
from PIL import Image, ImageFilter
from core import R, Vision, load_image, predict, probabilities, quality
import app


def main():
    checks = []
    rows = list(csv.DictReader((R / 'data/manifest.csv').open(encoding='utf-8')))
    splits = {s: {r['leaf_group'] for r in rows if r['split'] == s} for s in ['train', 'validation', 'test']}
    assert not (splits['train'] & splits['test'] or splits['train'] & splits['validation'] or splits['validation'] & splits['test'])
    assert len({r['pixel_sha256'] for r in rows}) == len(rows)
    for r in rows:
        assert hashlib.sha256((R / r['file']).read_bytes()).hexdigest() == r['sha256']
    checks.append({'check': 'All retained image hashes match; no decoded duplicate or group identifier crosses partitions', 'passed': True, 'images': len(rows)})
    vision = Vision()
    model = dict(np.load(R / 'models/classifier.npz'))
    samples = app.samples()
    assert len(samples) == 3
    predictions = list(csv.DictReader((R / 'results/test_predictions.csv').open(encoding='utf-8')))
    sample_results = []
    for s in samples:
        im = load_image(R / s['file'])
        got = predict(vision, model, im, True)
        want = next(r for r in predictions if r['file'] == s['file'])
        assert got['status'] == s['label']
        assert abs(got['score'] - float(want['score'])) < .00002
        overlay = base64.b64decode(got['explanation'].split(',')[1])
        assert Image.open(io.BytesIO(overlay)).size == (224, 224)
        sample_results.append({'class': s['label'], 'status': got['status'], 'score': got['score']})
    checks.append({'check': 'All three held-out demo images reproduce stored predictions and produce valid sensitivity maps', 'passed': True, 'results': sample_results})
    blank = predict(vision, model, Image.new('RGB', (256, 256), 'white'))
    assert blank['status'] == 'Retake photo' and not blank['scores']
    blur = load_image(R / samples[0]['file']).filter(ImageFilter.GaussianBlur(2))
    assert predict(vision, model, blur)['status'] == 'Retake photo'
    tiny = load_image(R / samples[0]['file']).resize((64, 64))
    assert predict(vision, model, tiny)['status'] == 'Retake photo'
    checks.append({'check': 'Blank, heavily blurred, and undersized images request a retake', 'passed': True})
    strict = {**model, 'threshold': np.asarray(1.01)}
    assert predict(vision, strict, load_image(R / samples[0]['file']))['status'] == 'Uncertain'
    checks.append({'check': 'Below-threshold scores return Uncertain; test-only strict threshold exercises this path', 'passed': True})
    app.vision, app.model = vision, model
    def req(method, route, data=None):
        body = json.dumps(data).encode() if data is not None else b''
        h = app.Handler.__new__(app.Handler)
        h.path = route
        h.headers = Message()
        h.headers['Content-Length'] = str(len(body))
        h.rfile, h.wfile = io.BytesIO(body), io.BytesIO()
        response = {}
        h.send_response = lambda code: response.update(status=code)
        h.send_header = lambda key, value: None
        h.end_headers = lambda: None
        (h.do_GET if method == 'GET' else h.do_POST)()
        return response['status'], h.wfile.getvalue()
    try:
        assert req('GET', '/')[0] == 200
        assert json.loads(req('GET', '/api/health')[1])['ready']
        assert len(json.loads(req('GET', '/api/samples')[1])) == 3
        assert req('GET', '/api/sample?id=0')[0] == 200
        assert req('GET', '/api/sample?id=-1')[0] == 400
        assert req('GET', '/report.html')[0] == 200
        assert req('GET', '/data/manifest.csv')[0] == 404
        image = base64.b64encode((R / samples[0]['file']).read_bytes()).decode()
        status, raw = req('POST', '/api/predict', {'image': image, 'tomato': True, 'explain': True})
        assert status == 200 and json.loads(raw)['status'] == samples[0]['label']
        assert req('POST', '/api/predict', {'image': image, 'tomato': False})[0] == 400
        assert req('POST', '/api/predict', {'image': 'not-an-image', 'tomato': True})[0] == 400
        checks.append({'check': 'Actual request handlers serve UI/report/examples, process a real photo with explanation, and reject invalid image/missing crop confirmation; exercised using memory streams', 'passed': True})
    finally:
        vision.close()
    result = {'passed': all(x['passed'] for x in checks), 'checks': checks, 'note': 'Functional verification and data integrity checks. Network/browser integration was not verified: the execution sandbox denied loopback client socket access (WinError 10013), so actual handlers were tested using memory streams. This does not establish field performance.'}
    (R / 'results/verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
