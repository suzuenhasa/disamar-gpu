"""Refresh the cache keys on the HTML's local assets, including CSS previews."""
from hashlib import sha256
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent


def refresh(path, resources):
    def add_key(match):
        source = match[1]
        version = sha256((path.parent / source).read_bytes()).hexdigest()[:12]
        return f'{source}?v={version}'

    old = path.read_text()
    new = re.sub(rf'({resources})(?:\?v=[a-f0-9]+)?', add_key, old)
    if old != new:
        path.write_text(new)


if __name__ == '__main__':
    # The thumbnails change the stylesheet's own hash, so update them first.
    refresh(ROOT / 'globe/viewer.css', r'[\w.-]+\.jpg')
    refresh(ROOT / 'orbit_3d_viewer.html', r'globe/[\w.-]+\.(?:css|js)')
