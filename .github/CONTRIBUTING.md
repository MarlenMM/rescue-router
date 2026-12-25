# Contributing

Bug reports, questions about the method and small fixes are welcome. For larger changes, please open an issue
first to discuss the approach.

## Set-up

```bash
uv sync --locked                 # Python 3.12, CPU environment from uv.lock
uv run pre-commit install        # ruff + the fast tests on every commit, as in CI
```

Use Node.js 22 for the viewer tests (verified on 22.24.0). Data and prediction caches are not in the repository; tests
that need them skip themselves (see the README's *Getting started*).

## Before you open a pull request

```bash
uv run ruff check src experiments media
uv run pytest -q
node --test app/test/*.test.mjs
# For viewer changes, run the browser regression with Google Chrome installed
uv run --no-project --python 3.12 --with playwright python app/test/viewer_browser.py
```

A few rules keep the published numbers trustworthy:

- **Keep both router implementations in sync**: `src/router.py` (the reference) and
  `app/js/router.js` (the viewer). A change to one needs the same change to the other; `app/test/router.test.mjs`
  compares statuses and tiers, plus costs and times within tolerance, using 400 scene × model pairs.
- **Edit the viewer under `app/`.** GitHub Actions runs `src/build_viewer.py` on push to `main` to produce the
  cache-busted static bundle deployed to GitHub Pages (`.github/workflows/pages.yml`).
- **Every interface string needs its Korean translation** in `app/js/i18n.js` (`app/test/i18n.test.mjs` checks this).
- **The study protocol is fixed.** `experiments/phase2/PROTOCOL.md` records the pre-registered experimental plan; a
  new experiment gets its own written plan before it runs.
- **For new experiments, use validation data for selection** and report results even if they do not improve the model.
  See [the data card](../DATA.md) for earlier decisions that used test results.

## Style

Python follows the existing code: ruff with the rules in `pyproject.toml`, lines up to 120 characters, short
docstrings that say what a function returns and why. Commit messages say what changed and why, in one line where
possible.
