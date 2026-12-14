import base64
import io
import json
from pathlib import Path
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps, ImageFilter
from scipy.special import softmax

R = Path(__file__).parent
LABELS = ['Early blight', 'Late blight', 'Healthy']


def load_image(x):
    a = Image.open(x)
    if a.width * a.height > 25000000:
        raise ValueError('Please resize images larger than 25 megapixels.')
    return ImageOps.exif_transpose(a).convert('RGB')


def tensor(im):
    a = np.asarray(ImageOps.fit(im, (224, 224), method=Image.Resampling.BILINEAR), dtype=np.float32) / 255
    a = (a - np.array([.485, .456, .406], dtype=np.float32)) / np.array([.229, .224, .225], dtype=np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1), dtype=np.float32)


class Vision:
    def __init__(self):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(R / 'models/features.onnx'), sess_options=opts, providers=['CPUExecutionProvider'])

    def extract_tensor(self, a):
        x = self.session.run(None, {self.session.get_inputs()[0].name: a[None]})[0].reshape(-1)
        if x.size != 1280:
            raise ValueError('Unexpected feature dimension')
        return x

    def extract(self, im):
        return self.extract_tensor(tensor(im))

    def close(self):
        pass


def baseline_features(im):
    im = ImageOps.fit(im, (128, 128))
    hsv = np.asarray(im.convert('HSV'))
    out = []
    for y in [0, 64]:
        for x in [0, 64]:
            for k in range(3):
                h, _ = np.histogram(hsv[y:y + 64, x:x + 64, k], bins=16, range=(0, 256))
                out.extend(h / h.sum())
    g = np.asarray(im.convert('L'), dtype=np.int16)
    c = g[1:-1, 1:-1]
    lbp = np.zeros(c.shape, dtype=np.uint8)
    for k, (dy, dx) in enumerate([(-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1)]):
        lbp |= ((g[1 + dy:127 + dy, 1 + dx:127 + dx] >= c).astype(np.uint8) << k)
    h = np.bincount(lbp.ravel(), minlength=256)
    out.extend(h / h.sum())
    return np.asarray(out, dtype=np.float32)


def quality(im):
    a = np.asarray(im.resize((224, 224)).convert('L'), dtype=np.float32)
    lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
    sharp, bright, spread = float(lap.var()), float(a.mean()), float(a.std())
    issues = []
    if min(im.size) < 128:
        issues.append('Image is too small; use at least 128 pixels on each side.')
    if sharp < 25:
        issues.append('Image appears blurry or lacks detail. Retake in focus.')
    if bright < 35:
        issues.append('Image is too dark. Use even natural light.')
    if bright > 225:
        issues.append('Image is too bright. Avoid glare and overexposure.')
    if spread < 12:
        issues.append('Image has very little detail. Show one complete leaf.')
    return {'passed': not issues, 'issues': issues, 'sharpness': round(sharp, 2), 'brightness': round(bright, 2), 'contrast': round(spread, 2)}


def probabilities(model, x):
    x = np.atleast_2d(x)
    z = (x - model['mean']) / model['scale']
    return softmax((z @ model['coef'].T + model['intercept']) / float(model['temperature']), axis=1)


def png_data(im):
    b = io.BytesIO()
    im.save(b, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def explain(vision, model, im, cls, grid=5):
    a = tensor(im)
    base = float(probabilities(model, vision.extract_tensor(a))[0, cls])
    h = np.zeros((grid, grid), dtype=np.float32)
    for y in range(grid):
        for x in range(grid):
            b = a.copy()
            b[:, y * 224 // grid:(y + 1) * 224 // grid, x * 224 // grid:(x + 1) * 224 // grid] = 0
            h[y, x] = max(0, base - float(probabilities(model, vision.extract_tensor(b))[0, cls]))
    if h.max() > 0:
        h /= h.max()
    h = np.asarray(Image.fromarray(h).resize((224, 224), Image.Resampling.BILINEAR))
    a = np.asarray(ImageOps.fit(im, (224, 224)), dtype=np.float32)
    color = np.empty_like(a)
    color[:] = [255, 90, 30]
    alpha = .6 * h[:, :, None]
    out = Image.fromarray(np.uint8(a * (1 - alpha) + color * alpha))
    return out


def predict(vision, model, im, explanation=False):
    q = quality(im)
    if not q['passed']:
        return {'status': 'Retake photo', 'quality': q, 'scores': [], 'message': ' '.join(q['issues'])}
    p = probabilities(model, vision.extract(im))[0]
    i = int(p.argmax())
    accepted = float(p[i]) >= float(model['threshold'])
    result = {'status': LABELS[i] if accepted else 'Uncertain', 'candidate': LABELS[i], 'score': round(float(p[i]), 5), 'threshold': round(float(model['threshold']), 3), 'quality': q, 'scores': [{'label': name, 'score': round(float(v), 5)} for name, v in zip(LABELS, p)], 'message': 'Prediction among three supported tomato classes. A high score does not verify crop identity or rule out an unsupported disease.' if accepted else 'Scores are too close or below the validation-selected threshold. Retake the image or ask a crop specialist.'}
    if explanation:
        result['explanation'] = png_data(explain(vision, model, im, i))
    return result
