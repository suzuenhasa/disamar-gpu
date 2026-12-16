"""Pack the NASA VIIRS grayscale grids as sparse WebGL brightness samples."""
from pathlib import Path
import argparse
import base64
import json
import zlib

import numpy as np


def encode(grid):
    # The high nibble stores a 4-bit display intensity. Store just the lit
    # cells, with a separate stream for runs of 15 or more dark cells.
    positions, = np.nonzero(grid.ravel() >= 10)
    values = grid.ravel()[positions].astype('u2')
    level = np.maximum(1, (values + 8) // 17)
    gaps = np.diff(positions, prepend=-1) - 1
    codes = ((level << 4) + np.minimum(gaps, 15)).astype('u1')
    runs = gaps[gaps >= 15] - 15
    extra = np.minimum(runs, 255).astype('u1')
    long_runs = (runs[runs >= 255] - 255).astype('<u4')
    raw = codes.tobytes() + extra.tobytes() + long_runs.tobytes()
    return dict(w=grid.shape[1], h=grid.shape[0], count=len(codes), runs=len(extra),
                data=base64.b64encode(zlib.compress(raw, 8)).decode('ascii'))


def write(dest, data, callback=None):
    text = json.dumps(data, separators=(',', ':'))
    dest.write_text(f'{callback}({text});\n' if callback else text)


def read_grid(folder, name, w, h):
    # libtiff scanlines keep memory bounded on the 21600-pixel source tiles.
    from PIL import Image
    path = folder / f'BlackMarble_2016_{name}.tif'
    Image.MAX_IMAGE_PIXELS = 21600**2
    with Image.open(path) as raster:
        if raster.size != (w, h) or raster.mode != 'RGB':
            raise ValueError(f'Unexpected grid in {path}')
        return np.asarray(raster.getchannel(0))


def pack(folder, target, web):
    target.mkdir(exist_ok=True, parents=True)
    world = encode(read_grid(folder, '3km_gray_geo', 13500, 6750))
    if web:
        # These three close-ups correspond to the featured orbit footprints.
        # Centre coordinates in degrees, then width and height in degrees.
        windows = [(-5, 31, 24, 14), (-83, 49, 22, 18), (-114, 51, 22, 16)]
        cuts = [np.zeros((h*240, w*240), 'u1') for _, _, w, h in windows]
    else:
        write(target/'world.js', world, 'loadNightGrid')
    for col, code in enumerate('ABCD'):
        for row in range(1 if web else 2):
            raster = read_grid(folder, f'{code}{row+1}_geo_gray', 21600, 21600)
            if web:
                for (lon, lat, w, h), cut in zip(windows, cuts):
                    x = (lon + 180 - w//2 - col*90)*240
                    y = (90 - lat - h//2)*240
                    a, b = max(0, -x), min(240*w, 21600-x)
                    if b > a:
                        cut[:, a:b] = raster[y:y+240*h, x+a:x+b]
            else:
                for i in range(3):
                    for j in range(3):
                        key = f'{col*3+i}-{row*3+j}'
                        block = raster[j*7200:(j+1)*7200, i*7200:(i+1)*7200]
                        write(target/f'{key}.js', dict(key=key, **encode(block)), 'loadNightGrid')
            del raster
    if web:
        write(target/'viirs.json', dict(world=world, regions=[
            dict(lon=lon, lat=lat, **encode(cut))
            for (lon, lat, _, _), cut in zip(windows, cuts)
        ]))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path, help='Folder with NASA grayscale GeoTIFFs')
    parser.add_argument('--web', type=Path, help='Write the compact hosted edition here')
    args = parser.parse_args()
    pack(args.folder, args.web or Path(__file__).resolve().parent/'globe'/'lights', bool(args.web))
