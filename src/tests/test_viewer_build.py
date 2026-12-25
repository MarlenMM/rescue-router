"""Static viewer build (src/build_viewer.py): building from app/ produces a clean, cache-busted bundle without tests
or ref.json fixtures, matching the GitHub Pages deployment artifact."""
import filecmp
import os
import shutil
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, 'src'))
import build_viewer  # noqa: E402

SKIP = {'test', 'ref.json', '.DS_Store', '__pycache__'}


def files(root):
    out = set()
    for d, dirs, fs in os.walk(root):
        dirs[:] = [x for x in dirs if x not in SKIP]
        out |= {os.path.relpath(os.path.join(d, f), root) for f in fs if f not in SKIP and not f.endswith('.pyc')}
    return out


def test_build_viewer_produces_clean_stamped_bundle(tmp_path):
    app = os.path.join(REPO, 'app')
    out = tmp_path / 'site'
    build_viewer.build(app, out)
    assert (out / '.nojekyll').is_file()
    assert not (out / 'test').exists()
    assert not list(out.rglob('ref.json'))
    expected = files(app)
    built = files(str(out)) - {'.nojekyll'}
    assert built == expected
    stamped = build_viewer.stamped(app)
    for rel in sorted(expected):
        if rel in stamped:
            assert (out / rel).read_text(encoding='utf-8') == stamped[rel]
        else:
            assert filecmp.cmp(os.path.join(app, rel), str(out / rel), shallow=False)


def test_cache_busting_changes_with_the_code(tmp_path):
    """The ?v= hash follows the scripts' contents: an edit to i18n.js gives the page and app.js new module URLs."""
    app = tmp_path / 'app'
    shutil.copytree(os.path.join(REPO, 'app', 'js'), app / 'js')
    shutil.copytree(os.path.join(REPO, 'app', 'css'), app / 'css')
    shutil.copy(os.path.join(REPO, 'app', 'index.html'), app / 'index.html')
    before = build_viewer.stamped(str(app))
    (app / 'js' / 'i18n.js').write_text((app / 'js' / 'i18n.js').read_text() + '\n// changed\n')
    after = build_viewer.stamped(str(app))
    assert before['index.html'] != after['index.html'] and before[os.path.join('js', 'app.js')] != after[os.path.join('js', 'app.js')]
