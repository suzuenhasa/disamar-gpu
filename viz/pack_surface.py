"""Match ground elevations to the exact DISAMAR points exported for the globe."""
from pathlib import Path
import base64
import json
import zlib

import h5py
import numpy as np
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parent


def match(orbit):
    source = root.parent / 'out' / f'orbit{orbit}_zero_l2_5band_fullswath_clean.nc'
    if not source.exists():
        return None
    meta = json.loads((root / 'data' / f'orbit{orbit}_meta.json').read_text())
    layer = meta['layers']['ours_5band']
    points = np.fromfile(root / 'data' / f'orbit{orbit}_layers.bin', '<f4',
                         offset=4 * layer['offset_floats'], count=layer['count'] * layer['stride'])
    xyz = np.ascontiguousarray(points.reshape(-1, layer['stride'])[:, :3])
    with h5py.File(source) as f:
        product = f['PRODUCT']
        lat, lon, mid, ground = [product[k][0].ravel() for k in
                                ['latitude', 'longitude', 'aerosol_mid_height', 'surface_altitude']]
    valid = np.where((np.abs(lat) <= 90) & (np.abs(lon) <= 180) & (mid > 0) & (mid < 15000))[0]
    _, ids = cKDTree(np.column_stack((lat[valid], lon[valid]))).query(xyz[:, :2])
    selected = valid[ids]
    coords = np.column_stack((lat[selected], lon[selected], mid[selected] / 1000))
    if not np.allclose(coords, xyz, atol=1.e-5, rtol=0):
        raise ValueError(f'Orbit {orbit} does not match the source file. Re-export it first.')
    values = ground[selected]
    if not np.all(np.isfinite(values) & (np.abs(values) < 10000) & (values <= mid[selected])):
        raise ValueError(f'Invalid surface elevation for orbit {orbit}')
    packed = zlib.compress(np.rint(values).astype('<i2').tobytes(), 6)
    return dict(checksum=zlib.adler32(xyz.tobytes()), metres=base64.b64encode(packed).decode('ascii'))


if __name__ == '__main__':
    result = {}
    for path in sorted((root / 'data').glob('orbit*_meta.json')):
        key = str(json.loads(path.read_text())['orbit'])
        record = match(key)
        if record:
            result[key] = record
            print(f'Matched orbit {key}')
    if not result:
        raise SystemExit('No matching five-band NetCDF files found in out/')
    target = root / 'globe' / 'surface.js'
    target.write_text('// Generated with pack_surface.py. Ground elevation in metres.\n'
                      'window.surfaceRecords=' + json.dumps(result, separators=(',', ':')) + ';\n')
