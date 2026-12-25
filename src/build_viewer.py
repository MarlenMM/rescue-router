"""Build the static web viewer: app/ -> _site/ (clean copy without tests, with cache-busted asset URLs). CPU only.

    python src/build_viewer.py [--out _site]

Run src/export_web_assets.py first (scene assets in app/scenes/), and `node --test app/test/router.test.mjs`.
The per-scene ref.json (Python reference for the parity test) is not copied. The built page loads its own scripts and
stylesheet with ?v=<hash of their contents> (index.html -> js/app.js, css/style.css; app.js -> its modules), so a
browser never mixes files from two builds (GitHub Pages caches static assets for up to 10 minutes). app/ itself stays
unstamped for local development. GitHub Actions runs this script in `.github/workflows/pages.yml` to publish
https://marlenmm.github.io/rescue-router/.
"""

import argparse
import hashlib
import os
import re
import shutil
import tempfile
from pathlib import Path

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = shutil.ignore_patterns('test', 'ref.json', '.DS_Store', '*.pyc', '__pycache__')   # ref.json: JS parity test only


def stamped(app):
    """{relative path: text} of the files the build rewrites: index.html and js/app.js with ?v=<content hash> on every
    reference to the viewer’s scripts and stylesheet (vendored Leaflet keeps its integrity-pinned URLs)"""
    h = hashlib.sha256()
    for rel in ('js/app.js', 'js/i18n.js', 'js/router.js', 'js/scenebuild.js', 'css/style.css'):
        h.update(rel.encode() + b'\0' + open(os.path.join(app, rel), 'rb').read())
    v = h.hexdigest()[:10]
    html = open(os.path.join(app, 'index.html'), encoding='utf-8').read()
    html = re.sub(r'(src|href)="(js/app\.js|css/style\.css)"', rf'\1="\2?v={v}"', html)
    js = open(os.path.join(app, 'js', 'app.js'), encoding='utf-8').read()
    js = re.sub(r"from '\./(router|i18n|scenebuild)\.js'", rf"from './\1.js?v={v}'", js)
    assert html.count(f'?v={v}') == 2 and js.count(f'?v={v}') == 3, 'cache-busting: a reference was not found'
    return {'index.html': html, os.path.join('js', 'app.js'): js}


def check_destination(out, staged):
    """Accept an empty destination or a previous viewer build with no unrelated entries."""
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError(f'expected a directory, not a link or file: {out}')
    if not out.exists() or not any(out.iterdir()):
        return
    for marker in ('.nojekyll', 'index.html', 'js/app.js'):
        if not (out / marker).is_file():
            raise ValueError(f'not a viewer build: {out}. Use a new or empty directory.')
    if b'<title>Rescue Router</title>' not in (out / 'index.html').read_bytes():
        raise ValueError(f'not a Rescue Router viewer: {out}')
    for old in out.rglob('*'):
        new = staged / old.relative_to(out)
        if old.is_symlink() or not ((old.is_file() and new.is_file()) or (old.is_dir() and new.is_dir())):
            raise ValueError(f'refusing to remove {old}. Move it aside or use a new output directory.')


def build(app, out):
    """Stage on the same filesystem. Leave the previous viewer intact if copying or stamping fails."""
    out = Path(os.path.abspath(out))
    if out.resolve().is_relative_to(Path(app).resolve()):
        raise ValueError('output must be outside the viewer source directory')
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix='.viewer-') as tmp:
        staged, previous = Path(tmp) / 'new', Path(tmp) / 'previous'
        shutil.copytree(app, staged, ignore=SKIP)
        for rel, text in stamped(app).items():
            (staged / rel).write_text(text, encoding='utf-8')
        (staged / '.nojekyll').touch()
        check_destination(out, staged)
        if out.exists():
            out.rename(previous)
        try:
            staged.rename(out)
        except OSError:
            if previous.exists():
                previous.rename(out)
            raise


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(ROOT, '_site'), help='new or empty folder, or a prior viewer build')
    a = ap.parse_args()
    try:
        build(os.path.join(ROOT, 'app'), a.out)
    except ValueError as e:
        ap.error(str(e))
    n = sum(len(f) for _, _, f in os.walk(a.out))
    size = sum(os.path.getsize(os.path.join(d, x)) for d, _, f in os.walk(a.out) for x in f)
    print(f'{a.out}: {n} files, {size / 1e6:.1f} MB')


if __name__ == '__main__':
    main()
