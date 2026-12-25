"""End-to-end checks using a stamped viewer build and installed Google Chrome.

    uv run --no-project --python 3.12 --with playwright python app/test/viewer_browser.py
"""

import csv
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys
import tempfile
from threading import Thread

from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import build_viewer  # noqa: E402


def test_viewer(page, url):
    errors = []
    page.on('pageerror', lambda e: errors.append(str(e)))
    page.on('response', lambda r: errors.append((r.status, r.url)) if r.status >= 400 else None)
    for scene, house, expected in [('6468', 6, 'on foot'), ('7595', 1, 'boat')]:
        page.goto(f'{url}#s=floodnet_{scene}&mo=b&h={house}')
        expect(page.locator('#routeCard h3')).to_have_text('Truck access predicted under both routing settings.')
        expect(page.locator('#routeCard h3 + .mismatch')).to_have_text(f'Labelled map: {expected}')
        expect(page.locator('#routeCard .tierline')).to_contain_text('99.4%')

    with page.expect_response(lambda r: r.url.endswith('/models/floodnet_lraspp.json')) as response:
        page.locator('#uploadFile').set_input_files(ROOT / 'demo/uploads/floodnet_7307.jpg')
    model = response.value.json()
    assert model['model_name'] == 'LR-ASPP-MobileNetV3'
    expect(page.locator('#model')).to_contain_text(model['model_name'], timeout=60000)
    expect(page.locator('.seg.models')).to_be_hidden()
    expect(page.locator('[data-model][aria-checked=true]')).to_have_count(0)
    assert page.evaluate('rr.state.s.meta.run') == model['run']
    with page.expect_download() as download:
        page.locator('#csvHouses').click()
    assert download.value.suggested_filename.endswith('_lr-aspp-mobilenetv3_houses.csv')
    with download.value.path().open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == page.evaluate('rr.state.s.blds.length') > 0
    assert all(row['model'] == model['model_name'] for row in rows)
    page.pdf(format='A4')
    assert model['model_name'] in page.locator('#briefing').text_content()
    page.goto(f'{url}#s=rescuenet_12195')
    expect(page.locator('[data-model=a][aria-checked=true]')).to_be_visible()
    expect(page.locator('#model')).to_contain_text('Chameleon')
    page.wait_for_load_state('networkidle')
    assert not errors, errors


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='rr_viewer_test_') as tmp:
        built = Path(tmp) / 'site'
        build_viewer.build(ROOT / 'app', built)
        handler = partial(SimpleHTTPRequestHandler, directory=built)
        with ThreadingHTTPServer(('127.0.0.1', 0), handler) as server, sync_playwright() as pw:
            Thread(target=server.serve_forever, daemon=True).start()
            try:
                browser = pw.chromium.launch(channel='chrome')
                test_viewer(browser.new_page(locale='en-US'), f'http://127.0.0.1:{server.server_port}/')
                browser.close()
                print('Viewer checks passed')
            finally:
                server.shutdown()
