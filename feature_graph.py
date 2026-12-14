from pathlib import Path
import json


def varint(b, i):
    n, s = 0, 0
    while True:
        v = b[i]
        i += 1
        n |= (v & 127) << s
        if v < 128:
            return n, i
        s += 7


def enc(n):
    b = bytearray()
    while n > 127:
        b.append((n & 127) | 128)
        n >>= 7
    b.append(n)
    return bytes(b)


def fields(b):
    i = 0
    while i < len(b):
        start = i
        key, i = varint(b, i)
        wire, num = key & 7, key >> 3
        if wire == 2:
            size, i = varint(b, i)
            value = b[i:i + size]
            i += size
        elif wire == 0:
            value, i = varint(b, i)
        elif wire in (1, 5):
            size = 8 if wire == 1 else 4
            value = b[i:i + size]
            i += size
        else:
            raise ValueError('Unsupported protobuf wire type')
        yield num, wire, value, b[start:i]


def msg(k, b):
    return enc(k * 8 + 2) + enc(len(b)) + b


def build():
    r = Path(__file__).parent
    original = (r / 'models/mobilenetv2-original.onnx').read_bytes()
    graph = next(v for k, w, v, raw in fields(original) if k == 7)
    nodes = []
    for k, w, v, raw in fields(graph):
        if k != 1:
            continue
        a = list(fields(v))
        op = next(x[2].decode() for x in a if x[0] == 4)
        outputs = [x[2].decode() for x in a if x[0] == 2]
        nodes.append((op, outputs))
    pools = [(op, outputs) for op, outputs in nodes if op == 'GlobalAveragePool']
    if len(pools) != 1:
        raise ValueError('Expected one global average pooling node: ' + str(nodes[-10:]))
    name = pools[0][1][0]
    shape = b''.join(msg(1, enc(8) + enc(n)) for n in [1, 1280, 1, 1])
    tensor_type = enc(8) + enc(1) + msg(2, shape)
    info = msg(1, name.encode()) + msg(2, msg(1, tensor_type))
    new_graph = b''.join(raw for k, w, v, raw in fields(graph) if k != 12) + msg(12, info)
    result = b''.join(msg(7, new_graph) if k == 7 else raw for k, w, v, raw in fields(original))
    (r / 'models/features.onnx').write_bytes(result)
    (r / 'models/backbone.json').write_text(json.dumps({'architecture': 'MobileNetV2', 'source': 'https://huggingface.co/onnxmodelzoo/mobilenetv2-12/resolve/main/mobilenetv2-12.onnx', 'output': name, 'features': 1280, 'change': 'Expose global average pooled features instead of ImageNet class scores; original classifier nodes are unused.'}, indent=2))
    print('Feature output:', name, '\nLast nodes:', nodes[-7:])


if __name__ == '__main__':
    build()
