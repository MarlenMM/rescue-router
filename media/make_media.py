"""Make the README media and the viewer's link-preview image from the static viewer (app/). CPU only, a few minutes.

    python3 -m http.server 8766 --bind 127.0.0.1 --directory app &
    uv run --no-project --python 3.12 --with playwright --with pillow python media/make_media.py

Drives the installed Google Chrome through Playwright (channel "chrome", no browser download). Writes:
  media/hero.webp            FloodNet 7590 house 0 from a chosen entry point: truck, boat and foot on the Chameleon map, then
                             on the DeepLabV3 map; the swipe comparison with the labelled map
  media/upload.webp          "Try your own drone photo" on photos outside the viewer's 200 (the one with most boat houses)
  media/social-preview.jpg   1280x640, for the repository's social preview
  app/og.jpg                 the same image, the viewer's link preview
The animation is filmed one frame at a time on a stepped page clock. The cursor and its click ripple are drawn into the
page (DOM), nothing else on the page is changed; the camera moves are crops of the page.
"""
import argparse
import asyncio
import io
import os
import re

from PIL import Image
from playwright.async_api import async_playwright

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# photos outside the viewer's 200: a FloodNet test photo and validation photos later included in confirm100
UPLOADS = [os.path.join(REPO, 'demo', 'uploads', 'floodnet_7307.jpg')] + sorted(
    os.path.join(REPO, 'demo', 'uploads', 'floodnet_val', f)
    for f in os.listdir(os.path.join(REPO, 'demo', 'uploads', 'floodnet_val')) if f.endswith('.jpg'))

CURSOR = r"""
(() => {
  if (document.getElementById('__cur')) return;
  const st = document.createElement('style');
  st.textContent = `#__cur { position: fixed; left: 0; top: 0; z-index: 2147483647; pointer-events: none; width: 26px;
      height: 26px; margin: -2px 0 0 -3px; filter: drop-shadow(0 1px 2px rgba(0,0,0,.7)); }
    .__rip { position: fixed; z-index: 2147483646; pointer-events: none; width: 36px; height: 36px; margin: -18px 0 0 -18px;
      border-radius: 50%; border: 3px solid #22d3ee; background: rgba(34,211,238,.25); animation: __rip .5s ease-out forwards; }
    @keyframes __rip { from { transform: scale(.3); opacity: 1; } to { transform: scale(1.4); opacity: 0; } }`;
  document.head.appendChild(st);
  const cur = document.createElement('div'); cur.id = '__cur';
  cur.innerHTML = '<svg width="26" height="26" viewBox="0 0 26 26"><path d="M3 2 L3 21.5 L8.3 16.6 L11.8 24.5 L15.6 22.9 L12.1 15.2 L19.2 15.2 Z" fill="#fff" stroke="#000" stroke-width="1.7" stroke-linejoin="round"/></svg>';
  document.body.appendChild(cur);
  addEventListener('mousemove', (e) => { cur.style.transform = `translate(${e.clientX}px, ${e.clientY}px)`; }, true);
  addEventListener('mousedown', (e) => {
    const r = document.createElement('div'); r.className = '__rip';
    r.style.left = e.clientX + 'px'; r.style.top = e.clientY + 'px';
    document.body.appendChild(r); setTimeout(() => r.remove(), 600);
  }, true);
})();
"""

# screen point of a house badge (image pixels -> map container -> page)
HOUSE_PT = """(id) => { const s = rr.state.s, b = s.blds.find(b => b.id === id),
  p = rr.map.latLngToContainerPoint(L.latLng(s.H - b.centroid[1], b.centroid[0])),
  r = document.getElementById('map').getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; }"""

# screen point of an image pixel
IMAGE_PT = """([x, y]) => { const p = rr.map.latLngToContainerPoint(L.latLng(rr.state.s.H - y, x)),
  r = document.getElementById('map').getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; }"""


# fit the photo into the area the title card, the panel and the counter leave free; zoomSnap so it fills it
FRAME = """() => { const m = rr.map, q = (s) => document.querySelector(s).getBoundingClientRect();
  if (!m.__fit) {
    m.__fit = m.fitBounds.bind(m); m.options.zoomSnap = 0.05;
    m.fitBounds = (b) => m.__fit(b, { paddingTopLeft: [q('.dock').right - 4, q('.title').bottom + 8],
                                     paddingBottomRight: [innerWidth - q('#panel').left + 10, 14] });
  }
  m.fitBounds([[0, 0], [rr.state.s.H, rr.state.s.W]]); }"""

# houses whose badge is on screen and clear of the cards, with one of the given statuses
# (0 truck, 1 boat, 2 boat then on foot / on foot, 3 no route)
CANDIDATES = """(want) => { const s = rr.state.s, q = (sel) => document.querySelector(sel).getBoundingClientRect();
  const free = { l: q('.dock').right + 10, t: q('.title').bottom + 30, r: q('#panel').left - 30, b: innerHeight - 40 };
  const pt = (b) => { const p = rr.map.latLngToContainerPoint(L.latLng(s.H - b.centroid[1], b.centroid[0])),
    r = document.getElementById('map').getBoundingClientRect(); return [p.x + r.left, p.y + r.top]; };
  return s.blds.filter((b, i) => want.includes(s.status.pred[i])).filter((b) => { const [x, y] = pt(b);
    return x > free.l && x < free.r && y > free.t && y < free.b; }).map((b) => b.id); }"""


async def pick_house(page, want=(2, 1)):
    """the visible house whose route (on the prediction) has the most legs, then the most metres: truck, boat, on foot"""
    best = None
    for hid in await page.evaluate(CANDIDATES, list(want)):
        await page.evaluate(FRAME)
        await page.mouse.click(*(await page.evaluate(HOUSE_PT, hid)))
        await page.wait_for_timeout(250)
        text = await page.locator('#routeCard .eta').inner_text()
        legs = [int(m) for m in re.findall(r'(?:truck|boat|on foot) (\d+) m', text)]
        score = (sum(m > 0 for m in legs), sum(legs))
        if best is None or score > best[0]:
            best = (score, hid)
        await page.keyboard.press('Escape')
    await page.evaluate(FRAME)
    await page.wait_for_timeout(400)
    print(f'Chosen house {best[1]} for {page.url}')
    return best[1]


class Film:
    """Films the page frame by frame: the page clock moves 1/fps at a time, so speeds are the viewer's own on any computer.
    The camera shows the whole page or a closer part of it: (left, top, width) in page pixels, always at the page's shape."""

    def __init__(self, page, fps, size, cursor):
        self.page, self.fps, self.size, self.pos = page, fps, size, cursor
        self.whole = self.view = (0, 0, page.viewport_size['width'])
        self.path, self.frames = [], []

    async def start(self):
        await self.page.mouse.move(*self.pos)
        await self.page.clock.pause_at(await self.page.evaluate('Date.now()') + 500)

    async def frame(self):
        n = len(self.frames)
        await self.page.clock.run_for(round((n + 1) * 1000 / self.fps) - round(n * 1000 / self.fps))
        im = Image.open(io.BytesIO(await self.page.screenshot(type='jpeg', quality=95))).convert('RGB')
        if self.path:
            self.view = self.path.pop(0)
        k = im.width / self.whole[2]
        x, y, w = (v * k for v in self.view)
        self.frames.append(im.resize(self.size, Image.LANCZOS, box=(x, y, x + w, y + w * im.height / im.width)))

    def camera(self, view, seconds=0.25):
        """move to a view during the next frames"""
        n = round(seconds * self.fps)
        self.path = [tuple(p + (q - p) * smooth(k / n) for p, q in zip(self.view, view)) for k in range(1, n + 1)]

    async def hold(self, seconds):
        for _ in range(round(seconds * self.fps)):
            await self.frame()

    async def glide(self, x, y, seconds=0.6):
        (x0, y0), n = self.pos, round(seconds * self.fps)
        for k in range(1, n + 1):
            e = smooth(k / n)
            await self.page.mouse.move(x0 + (x - x0) * e, y0 + (y - y0) * e)
            await self.frame()
        self.pos = (x, y)

    async def click(self, x, y, seconds=0.6):
        await self.glide(x, y, seconds)
        await self.page.mouse.down()
        await self.frame()
        await self.page.mouse.up()

    async def centre(self, sel):
        b = await self.page.locator(sel).first.bounding_box()
        return b['x'] + b['width'] / 2, b['y'] + b['height'] / 2

    async def scroll(self, dy, seconds):
        n = round(seconds * self.fps)
        for _ in range(n):
            await self.page.mouse.wheel(0, dy / n)
            await self.frame()


def smooth(t):
    return t * t * (3 - 2 * t)


async def open_scene(ctx, url, w, h, dsf):
    page = await ctx.new_page()
    await page.set_viewport_size({'width': w, 'height': h})
    await page.goto(url)
    await page.wait_for_function('window.rr && rr.state.s && rr.state.s.blds.length > 0', timeout=60000)
    await page.wait_for_timeout(1500)
    return page


async def hero(browser, base, out):
    """one house on two models: choose the entry point, then truck, boat and foot on each map, then the labelled map"""
    W, H, DSF, FPS, OUT = 1280, 720, 1.5, 12, (1280, 720)
    ENTRY, HOUSE = (602, 554), 0                                               # image pixels; the house's number in the scene
    ctx = await browser.new_context(device_scale_factor=DSF)
    await ctx.clock.install()
    page = await open_scene(ctx, base + '#s=floodnet_7590', W, H, DSF)
    await page.evaluate("""() => { const b = document.getElementById('panelBody'), e = document.getElementById('entryAuto');
      b.scrollTop += e.getBoundingClientRect().bottom - b.getBoundingClientRect().bottom + 40; }""")   # Entry point section
    # all 14 houses between the cards and the panel; the right edge of the photo, without houses, runs under the panel
    left, right = await page.evaluate("""() => { const m = rr.map, q = (s) => document.querySelector(s).getBoundingClientRect(),
      l = q('.dock').right, r = q('#panel').left; m.options.zoomSnap = 0.05;
      m.fitBounds([[0, 0], [rr.state.s.H, 690]], { animate: false, paddingTopLeft: [l - 4, 200],
        paddingBottomRight: [innerWidth - r + 8, 22] }); return [l, r]; }""")
    close = (0, H - (right - 6) * H / W, right - 6)                            # the cards and the photo, without the panel
    await page.wait_for_timeout(600)
    await page.evaluate(CURSOR)
    f = Film(page, FPS, OUT, (W * 0.62, H * 0.62))
    await f.start()
    house = await page.evaluate(HOUSE_PT, HOUSE)

    await f.hold(0.4)
    await f.click(*await f.centre('#entryPick'))                               # choose where the team enters
    await f.hold(0.2)
    await f.click(*(await page.evaluate(IMAGE_PT, ENTRY)))
    await f.hold(0.3)
    f.camera(close)
    await f.click(*house, 0.8)                                                 # Chameleon: truck, boat, on foot
    await f.hold(6.0)
    f.camera(f.whole)
    await f.glide(W - 170, 90, 0.6)
    await f.scroll(await page.evaluate("""() => document.getElementById('modelNote').parentElement.getBoundingClientRect().top
      - document.getElementById('panelBody').getBoundingClientRect().top - 10"""), 0.8)
    await f.click(*await f.centre('.seg button[data-model="b"]'), 0.5)         # DeepLabV3: the same trip on its own map
    await page.wait_for_function("rr.state.s.model === 'b' && rr.state.sel && rr.state.s.status.other")
    await f.hold(1.0)
    f.camera(close)
    await f.click(*house, 0.8)
    await f.hold(6.0)
    f.camera(f.whole)
    await f.click(*await f.centre('.seg button[data-src="swipe"]'), 0.7)       # prediction against the labelled map
    await f.hold(0.3)
    x, y = await f.centre('#swipeHandle')
    await f.glide(x, y, 0.5)
    await page.mouse.down()
    await f.glide(x - 190, y, 1.0)
    await f.glide(x + 170, y, 1.4)
    await page.mouse.up()
    await f.hold(0.8)
    f.frames[0].save(out, save_all=True, append_images=f.frames[1:], duration=round(1000 / FPS), loop=0, quality=72,
                     method=6, minimize_size=True)
    print(f'{out}: {len(f.frames)} frames, {len(f.frames) / FPS:.1f} s, {os.path.getsize(out) / 1e6:.2f} MB')
    await ctx.close()


async def upload(browser, base, out):
    """map each candidate photo in the browser, keep the one with the most houses that need the boat"""
    W, H, DSF = 1280, 760, 1.5
    ctx = await browser.new_context(device_scale_factor=DSF)
    page = await open_scene(ctx, base + '#s=floodnet_9107', W, H, DSF)
    best = None
    for k, photo in enumerate(UPLOADS, 1):
        async with page.expect_file_chooser() as fc:
            await page.click('#uploadBtn')
        await (await fc.value).set_files(photo)
        await page.wait_for_function(f"rr.state.key === 'local/{k}' && rr.state.s && rr.state.s.meta && rr.state.s.meta.upload",
                                     timeout=120000)
        st = await page.evaluate('rr.state.s.status.pred')
        n = sum(v in (1, 2) for v in st)
        print(f'  {os.path.basename(photo)}: {len(st)} houses, {n} by boat or on foot')
        if best is None or n > best[0]:
            best = (n, k, photo)
    await page.evaluate(f"location.hash = 's=local/{best[1]}'")
    await page.wait_for_function(f"rr.state.key === 'local/{best[1]}'")
    await page.evaluate(FRAME)
    await page.wait_for_timeout(800)
    hid = await pick_house(page)
    await page.mouse.click(*(await page.evaluate(HOUSE_PT, hid)))
    await page.wait_for_timeout(6000)
    png = await page.screenshot()
    Image.open(io.BytesIO(png)).convert('RGB').resize((1600, 950), Image.LANCZOS).save(out, quality=82, method=6)
    print(f'{out}: {os.path.basename(best[2])}, house {hid}, {os.path.getsize(out) / 1e6:.2f} MB')
    await ctx.close()


async def social(browser, base, outs):
    W, H = 1280, 640
    ctx = await browser.new_context(device_scale_factor=1)
    page = await open_scene(ctx, base + '#s=floodnet_7301&mo=b', W, H, 1)
    await page.add_style_tag(content='#panel { display: none !important; }')       # the map and its cards only
    await page.evaluate("document.getElementById('panel').getBoundingClientRect = () => ({ left: innerWidth - 14 })")
    await page.evaluate(FRAME)
    await page.wait_for_timeout(600)
    hid = await pick_house(page)
    await page.mouse.click(*(await page.evaluate(HOUSE_PT, hid)))
    await page.wait_for_timeout(6000)
    await page.mouse.move(W - 2, H - 2)
    im = Image.open(io.BytesIO(await page.screenshot())).convert('RGB')
    for o in outs:
        im.save(o, quality=88, optimize=True, progressive=True)
        print(f'{o}: {os.path.getsize(o) / 1e6:.2f} MB')
    await ctx.close()


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default='http://127.0.0.1:8766/', help='URL of the built viewer')
    ap.add_argument('--only', choices=['hero', 'upload', 'social'])
    a = ap.parse_args()
    media = os.path.join(REPO, 'media')
    async with async_playwright() as p:
        browser = await p.chromium.launch(channel='chrome')
        if a.only in (None, 'hero'):
            await hero(browser, a.base, os.path.join(media, 'hero.webp'))
        if a.only in (None, 'upload'):
            await upload(browser, a.base, os.path.join(media, 'upload.webp'))
        if a.only in (None, 'social'):
            await social(browser, a.base, [os.path.join(media, 'social-preview.jpg'), os.path.join(REPO, 'app', 'og.jpg')])
        await browser.close()


if __name__ == '__main__':
    asyncio.run(main())
