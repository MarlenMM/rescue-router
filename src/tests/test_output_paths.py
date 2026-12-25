"""Viewer builds and temporary upload workspaces must leave unrelated files alone."""

from pathlib import Path
import shutil
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import build_viewer as static  # noqa: E402
import gradio_viewer as gradio  # noqa: E402


@pytest.fixture
def app(tmp_path):
    src = tmp_path / 'app'
    for part in ('css', 'js'):
        shutil.copytree(ROOT / 'app' / part, src / part)
    shutil.copy(ROOT / 'app/index.html', src)
    return src


def test_rebuild_own_output_only(tmp_path, app):
    out = tmp_path / 'viewer'
    static.build(app, out)
    old = (out / 'index.html').read_bytes()
    with (app / 'js/i18n.js').open('a') as f:
        f.write('// changed')
    static.build(app, out)
    assert (out / 'index.html').read_bytes() != old
    extra = out / 'js/keep.txt'
    extra.write_text('mine')
    with pytest.raises(ValueError):
        static.build(app, out)
    assert extra.read_text() == 'mine'
    extra.unlink()
    (out / 'js/i18n.js').unlink()
    (out / 'js/i18n.js').symlink_to(app / 'js/i18n.js')
    with pytest.raises(ValueError):
        static.build(app, out)
    assert (out / 'js/i18n.js').is_symlink()


def test_interrupted_build_preserves_previous_viewer(tmp_path, app, monkeypatch):
    out = tmp_path / 'viewer'
    static.build(app, out)
    old = (out / 'index.html').read_bytes()

    def fail(_):
        raise OSError('stamping failed')

    monkeypatch.setattr(static, 'stamped', fail)
    with pytest.raises(OSError):
        static.build(app, out)
    assert (out / 'index.html').read_bytes() == old


def test_refuse_unrelated_destination_or_link(tmp_path, app):
    out = tmp_path / 'keep'
    out.mkdir()
    (out / '.hidden').write_text('mine')
    link = tmp_path / 'link'
    link.symlink_to(out, target_is_directory=True)
    for path in (link, out, app / 'nested'):
        with pytest.raises(ValueError):
            static.build(app, path)
        with pytest.raises(ValueError), gradio.prepare_viewer(app, path):
            pytest.fail('unexpected workspace')
    assert (out / '.hidden').read_text() == 'mine'


def test_unique_upload_directories_and_cleanup(tmp_path, app):
    parent = tmp_path / 'new'
    with gradio.prepare_viewer(app, parent) as one, gradio.prepare_viewer(app) as two:
        assert one != two and Path(one).is_relative_to(parent)
        assert (Path(one) / 'scenes/up').is_dir() and (Path(two) / 'index.html').is_file()
        (parent / 'keep').touch()
    assert not Path(one).exists() and not Path(two).exists()
    assert (parent / 'keep').is_file()
