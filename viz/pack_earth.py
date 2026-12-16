"""Package the NASA Blue Marble colour and elevation rasters for file:// WebGL.

Run with the July and topography JPEGs listed in globe/NOTICE.txt.
Requires the libjpeg command line utilities djpeg, cjpeg and jpegtran.
"""
import argparse
import base64
from pathlib import Path
import subprocess
import zlib


def bundle(land, elevation, dest):
    # Decode both rasters at the same native JPEG scale. 8100 fits a WebGL
    # device with an 8192 limit, and leaves room for the satellite layers.
    width, height = 8100, 4050
    rgb = subprocess.check_output(['djpeg', '-scale', '3/8', '-rgb', land])
    assert rgb.startswith(f'P6\n{width} {height}\n255\n'.encode())
    day = subprocess.check_output(['cjpeg', '-quality', '94', '-optimize'], input=rgb)
    del rgb
    pgm = subprocess.check_output(['djpeg', '-scale', '3/8', '-grayscale', elevation])
    header = f'P5\n{width} {height}\n255\n'.encode()
    if not pgm.startswith(header) or len(pgm) != len(header)+width*height:
        raise ValueError('Expected the 21600 × 10800 NASA topography file')
    # WebGL DataTexture has its first row at the south pole.
    rows = memoryview(pgm)[len(header):]
    heights = b''.join(rows[y*width:(y+1)*width] for y in reversed(range(height)))
    packed = zlib.compress(heights, level=7)
    with dest.open('wb') as f:
        f.write(b'// NASA Earth Observatory. See NOTICE.txt and pack_earth.py.\n')
        f.write(f'window.earthDetail={{width:{width},height:{height},day:"data:image/jpeg;base64,'.encode())
        f.write(base64.b64encode(day))
        f.write(b'",elevation:"')
        f.write(base64.b64encode(packed))
        f.write(b'"};\n')


def native_tiles(land, elevation, dest):
    """Split only on JPEG block boundaries. Each optional tile covers 60°."""
    dest.mkdir(exist_ok=True)
    for y in range(3):
        for x in range(6):
            bounds = f'3600x3600+{3600*x}+{3600*y}'
            parts = [subprocess.check_output(['jpegtran', '-copy', 'none', '-crop', bounds, file])
                     for file in [land, elevation]]
            with (dest/f'{x}-{y}.js').open('wb') as output:
                output.write(b'// NASA Earth Observatory. See ../NOTICE.txt\n')
                output.write(f'earthTile("{x}-{y}","'.encode())
                output.write(b'","'.join(base64.b64encode(part) for part in parts))
                output.write(b'");\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('land', type=Path)
    parser.add_argument('elevation', type=Path)
    args = parser.parse_args()
    bundle(args.land, args.elevation, Path(__file__).resolve().parent / 'globe/earth-detail.js')
    native_tiles(args.land, args.elevation, Path(__file__).resolve().parent / 'globe/tiles')
