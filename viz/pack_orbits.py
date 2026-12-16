"""Make file:// copies of the existing viewer data. HTTP uses the original .bin files.
Run this after export_3d_layers.py if opening the viewer without a web server.
"""
import base64
import gzip
import json
from pathlib import Path

data = Path(__file__).resolve().parent / 'data'
for path in sorted(data.glob('orbit*_meta.json')):
    meta = json.loads(path.read_text())
    key = 'orbit' + str(meta['orbit'])
    raw = (data / (key + '_layers.bin')).read_bytes()
    if len(raw) != meta['total_floats'] * 4:
        raise ValueError('Data length does not match ' + str(path))
    packed = gzip.compress(raw, compresslevel=2, mtime=0)
    (data / (key + '.js')).write_text('window.localOrbit=[' + json.dumps(meta)
        + ',"' + base64.b64encode(packed).decode('ascii') + '"];\n')
    print(key, len(packed), 'compressed bytes')
coasts = data / 'coastlines.json'
if coasts.exists():
    (data / 'coastlines.js').write_text('window.localCoasts=' + coasts.read_text() + ';\n')
