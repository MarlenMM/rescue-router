"""The published comparison needs both the paired IoU report and full-test routing metrics."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ensemble  # noqa: E402
import rebuild_all as rebuild  # noqa: E402


def test_ensemble_checks(tmp_path, monkeypatch):
    assert len(rebuild.EXPECTED) == 14
    monkeypatch.setattr(rebuild, 'ROOT', str(tmp_path))
    monkeypatch.setattr(rebuild, 'EXPECTED', {})
    assert rebuild.check(chameleon_only=True)
    assert not rebuild.check()
    paired, routing = tmp_path / rebuild.PAIRED, tmp_path / rebuild.ROUTING
    paired.parent.mkdir(parents=True)
    paired.write_text(json.dumps({'all': {'models': {f'w=0.0 {rebuild.ENS}': {'value': .617}}}}))
    assert not rebuild.check()
    stats = {'stranded_f1': .817, 'false_safe_rate': 60 / 888}
    routing.write_text(json.dumps({'routing': {'lam5': stats}}))
    assert rebuild.check()
    stats['false_safe_rate'] = 105 / 949
    routing.write_text(json.dumps({'routing': {'lam5': stats}}))
    assert not rebuild.check()


def test_registered_candidates_are_ordered_simpler_first():
    assert ensemble.REGISTERED == sorted(ensemble.REGISTERED, key=ensemble.candidate_order)
    assert rebuild.ENS in ensemble.REGISTERED
