## What and why

<!-- What does this change, and why? Link the issue if there is one. -->

## Checks

- [ ] `uv run ruff check src experiments media` and `uv run pytest -q` pass
- [ ] `node --test app/test/*.test.mjs` passes (viewer or router changes)
- [ ] `uv run --no-project --python 3.12 --with playwright python app/test/viewer_browser.py` passes (viewer changes)
- [ ] Numbers in the README, model card or data card updated if a result changed
