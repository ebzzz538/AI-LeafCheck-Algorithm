import io
import json
import base64
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs
import numpy as np
from PIL import UnidentifiedImageError
from core import R, Vision, load_image, predict

lock = threading.Lock()
vision = None
model = None


def samples():
    import csv
    rows = list(csv.DictReader((R / 'results/test_predictions.csv').open(encoding='utf-8')))
    out = []
    for label in ['Early blight', 'Late blight', 'Healthy']:
        row = next((r for r in rows if r['true'] == label and r['prediction'] == label and r['accepted'] == 'True'), None)
        if row:
            out.append({'label': label, 'file': row['file']})
    return out


class Handler(BaseHTTPRequestHandler):
    def reply(self, code, body, mime='application/json'):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = urlparse(self.path)
        if p.path == '/api/health':
            return self.reply(200, {'ready': model is not None})
        if p.path == '/api/samples':
            return self.reply(200, [{'id': i, 'label': a['label']} for i, a in enumerate(samples())])
        if p.path == '/api/sample':
            try:
                i = int(parse_qs(p.query).get('id', ['-1'])[0])
                a = samples()
                if i < 0 or i >= len(a):
                    raise ValueError()
                return self.reply(200, (R / a[i]['file']).read_bytes(), 'image/jpeg')
            except (ValueError, IndexError):
                return self.reply(400, {'error': 'Unknown sample'})
        allowed = {'/': 'web/index.html', '/report.html': 'report.html', '/results/metrics.json': 'results/metrics.json'}
        if p.path in allowed:
            f = R / allowed[p.path]
            if f.exists():
                return self.reply(200, f.read_bytes(), 'text/html; charset=utf-8' if f.suffix == '.html' else 'application/json')
        return self.reply(404, {'error': 'Not found'})

    def do_POST(self):
        if self.path != '/api/predict':
            return self.reply(404, {'error': 'Not found'})
        try:
            size = int(self.headers.get('Content-Length', '0'))
            if size <= 0 or size > 12000000:
                return self.reply(413, {'error': 'Choose an image smaller than 8 MB.'})
            q = json.loads(self.rfile.read(size))
            if q.get('tomato') is not True:
                return self.reply(400, {'error': 'Confirm that the image shows a tomato leaf.'})
            raw = base64.b64decode(q['image'].split(',')[-1], validate=True)
            if len(raw) > 8000000:
                return self.reply(413, {'error': 'Choose an image smaller than 8 MB.'})
            im = load_image(io.BytesIO(raw))
            with lock:
                result = predict(vision, model, im, bool(q.get('explain', False)))
            result['scope'] = 'Tomato healthy / early blight / late blight only; benchmark prototype, not field-validated.'
            return self.reply(200, result)
        except (ValueError, KeyError, UnidentifiedImageError, OSError, ImageDecompressionError) as e:
            return self.reply(400, {'error': 'Could not read this image. Choose a valid JPEG, PNG, or WebP photo.'})
        except Exception:
            return self.reply(500, {'error': 'Prediction failed. Check the terminal for setup issues.'})

    def log_message(self, fmt, *args):
        print(fmt % args)


from PIL.Image import DecompressionBombError as ImageDecompressionError


def main():
    global vision, model
    vision = Vision()
    model = dict(np.load(R / 'models/classifier.npz'))
    server = ThreadingHTTPServer(('127.0.0.1', 8765), Handler)
    print('LeafCheck is ready: http://127.0.0.1:8765', flush=True)
    print('Press Ctrl+C to stop. Uploaded images stay in memory and are not saved.', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        vision.close()


if __name__ == '__main__':
    main()
