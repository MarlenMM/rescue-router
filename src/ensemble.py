"""Product-model choice: Chameleon, same-budget baselines, and their probability averages (PROTOCOL.md
"Model choice"). CPU only, from the caches.

Candidates (FloodNet, all trained on the same 50 photos):
  - 'chameleon': the reference Chameleon model with its tuned decode (guided filter -> val30 tau -> SAM);
  - '<baseline> argmax': each baseline run's own decode (argmax over the 5 classes + other; no tuning labels);
  - 'w=<w> <baseline>': P = w * Chameleon (guided-filtered, as in its decode) + (1 - w) * baseline softmax, per-class
    thresholds tuned on val30 (decode_tune rule, drivable-precision floor matching the reference model), no SAM;
    w = 0 is the baseline with tuned thresholds, w = 1 Chameleon without SAM.
--choose_on val30 (default): w chosen by its tuned val30 score, first baseline only.
--choose_on val30,confirm100 (the pre-registered rule): every candidate scored by mIoU of the confusion summed over
the two splits; the highest is the product model (ties: fewer labels used, i.e. argmax before tuned, then the
simpler model). Every candidate is reported on eval100 and the full test; the choice is marked.
--baselines_only: the same rule among the baselines alone (argmax and val30-tuned).

--paired [--baselines_only] (after the protocol choice): the chosen candidate (or the baseline-only choice) on the full test with the paired bootstrap the protocol
registers (2,000 resamples over photos, the same resamples for every model): chosen - Chameleon and
chosen - the plain baseline (argmax), all photos and without the label-error photos (amendment 1 item 6); it reads
the choice from ensemble_<first baseline>_choice.json and writes ..._choice_paired.{json,md}.

    python src/ensemble.py [--baseline baseline_deeplabv3_r50_50shot_s0[,...]] [--choose_on val30,confirm100] [--paired]
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import postproc_sweep as PS  # noqa: E402
from rr.final_decode import decode_photo, load_chosen  # noqa: E402
from rr.metrics import WET, confusion, decode, gt_classes, summarize  # noqa: E402
from rr.paths import RR_DATA  # noqa: E402

CHAM = 'floodnet_50shot_s0_stratified'
NAMES = PS.NAMES['floodnet']
WS = (0.0, 0.25, 0.5, 0.75, 1.0)
SPLITS = {'val30': ('floodnet_val_tune30', 'val'), 'confirm100': ('floodnet_val_confirm100', 'val'),
          'eval100': ('floodnet_test_eval100', 'test'), 'full': ('floodnet_test_full', 'test')}
REPORT = ('eval100', 'full')

# Registered baseline candidates (PROTOCOL.md amendments 1 and 3), ordered simpler-first for tie-breaking.
REGISTERED = [
    'baseline_deeplabv3_r50_50shot_s0',
    'baseline_deeplabv3_r50_50shot_s0_tta',
    'baseline_deeplabv3_r50_50shot_s0_st',
    'baseline_deeplabv3_r50_50shot_s0_st_tta',
    'baseline_deeplabv3_mbv3_50shot_s0_st',
    'baseline_lraspp_mbv3_50shot_s0_st',
    'baseline_deeplabv3_r50_50shot_s0_ens3',
    'baseline_deeplabv3_r50_50shot_s0_ens3_tta',
]


def candidate_order(run):
    """Tie-break order for baseline candidates (simpler first): single ResNet-50 before smaller self-trained models,
    plain before self-trained, no flips before flips, and seed ensembles after single networks."""
    return ('_ens3' in run, 'deeplabv3_r50' not in run, '_st' in run, run.endswith('_tta'), run)


def cache(folder, run, sf):
    for s in ('', '_fp16'):
        p = os.path.join(folder, 'preds', f'{run}_{sf}{s}.npz')
        if os.path.exists(p):
            return p
    return None


def photos(a, key):
    """yields per photo: (Chameleon guided-filtered probs, Chameleon reference class map, {baseline: probs}, label);
    None if a cache is missing. One photo at a time: the full test does not fit in memory as floats."""
    sf, split = SPLITS[key]
    sf_c = a.confirm_split if key == 'confirm100' and a.confirm_split else sf
    pc = None if a.baselines_only else cache(a.results, CHAM, sf_c)
    fb = {b: cache(a.baselines, b, sf_c) for b in a.baselines_list}
    if (pc is None and not a.baselines_only) or None in fb.values():
        return None
    return _photos(a, pc, fb, sf_c)


def _photos(a, pc, fb, sf_c):
    pb = {}
    for b, f in fb.items():
        zb = np.load(f)
        pb[b] = {str(i): P for i, P in zip(zb['ids'], zb['probs'])}
    root = os.path.join(RR_DATA, 'floodnet_r768', 'val' if '_val_' in sf_c else 'test')
    if pc is None:                                # --baselines_only: no Chameleon slots
        for i in pb[a.baselines_list[0]]:
            g = gt_classes(np.asarray(Image.open(os.path.join(root, 'labels', f'{i}.png'))))
            yield None, None, {b: pb[b][i].astype(np.float32) / 255 for b in pb}, g
        return
    zc = np.load(pc)
    dec = load_chosen(a.results, CHAM)
    for i, P in zip(zc['ids'], zc['probs']):
        i = str(i)
        img = np.asarray(Image.open(os.path.join(root, 'images', f'{i}.jpg')).convert('RGB'))
        P = P.astype(np.float32) / 255
        Pc = np.clip(PS.guided_filter(img.mean(2).astype(np.float32) / 255, P, 2, 1e-3), 0, 1)
        maps = [s for s in (sf_c, 'floodnet_test_full') if s in (dec.get('classmaps') or {})]
        cls_c = decode_photo(P, dec, img=img, split_file=maps[0] if maps else sf_c, photo_id=i, root=os.path.dirname(HERE))
        g = gt_classes(np.asarray(Image.open(os.path.join(root, 'labels', f'{i}.png'))))
        yield Pc, cls_c, {b: pb[b][i].astype(np.float32) / 255 for b in pb}, g


def choose_best(order, score, labels):
    """the registered rule: highest score (6 decimals); ties -> fewer labels, then the earlier (simpler) candidate"""
    return max(order, key=lambda n: (round(score[n], 6), -labels[n], -order.index(n)))


def mix(w, cham, base):
    return base if w == 0 else w * cham + (1 - w) * base


def argmax6(P):
    return np.concatenate([P, 1 - P.sum(0, keepdims=True)]).argmax(0).astype(np.uint8)


def _f3(d):
    return f"{d['value']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"


def _fd(d):
    return f"{d['value']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"


def route_choice(a, best, tau, ids, mixed, first, B, tag='_choice'):
    """router v3 on the chosen mix (its own probabilities and tau decode) on eval100 and the full test, paired with
    the reference Chameleon model and the plain baseline on the same photos and resamples"""
    import subprocess
    from bootstrap_ci import boot, f1_from
    from router import false_safe_from
    sys.path.insert(0, HERE)
    from baseline_report import cham_routing_file, per_photo_status
    run = 'product' + tag                                       # product_choice / product_choice_baselines
    preds = os.path.join(a.baselines, 'preds', f'{run}_floodnet_test_full.npz')
    np.savez_compressed(preds, ids=np.array(ids), probs=np.stack(mixed))
    dj = os.path.join(a.out, f'decode_{run}.json')
    json.dump(dict(tau=[float(t) for t in tau], what=best), open(dj, 'w'))
    out = {}
    for key, sf in (('eval100', 'floodnet_test_eval100'), ('full test', 'floodnet_test_full')):
        f = os.path.join(a.out, f'routing_{run}.json' if key == 'eval100' else f'routing_full_{run}.json')
        subprocess.run([sys.executable, os.path.join(HERE, 'route_eval.py'), '--dataset', 'floodnet', '--split_file', sf,
                        '--preds', preds, '--decode', dj, '--lams', '5', '--out', f], check=True, stdout=subprocess.DEVNULL)
        ch = per_photo_status(f)
        cc = per_photo_status(cham_routing_file(a.results, CHAM, sf))
        cb = per_photo_status(os.path.join(a.out, f'routing_{first}.json' if key == 'eval100' else f'routing_full_{first}.json'))
        common = sorted(set(ch) & set(cc) & set(cb))
        out[key] = dict(n=len(common))
        for m, fn in (('stranded_f1', f1_from), ('false_safe', false_safe_from)):
            v = {k: boot(c, common, fn, B, np.random.default_rng(0)) for k, c in (('chosen', ch), ('chameleon', cc), ('baseline', cb))}
            r = {k: x[0] for k, x in v.items()}
            for other in ('chameleon', 'baseline'):
                dd = v['chosen'][1] - v[other][1]
                r[f'vs_{other}'] = dict(value=r['chosen']['value'] - r[other]['value'], lo=float(np.percentile(dd, 2.5)),
                                        hi=float(np.percentile(dd, 97.5)))
            out[key][m] = r
    return out


def paired_report(a, B=2000, tag='_choice'):
    """the registered choice on the full test: paired bootstrap vs Chameleon and vs the plain baseline"""
    from bootstrap_ci import boot
    from label_audit import errors
    first = a.baselines_list[0]
    d = json.load(open(os.path.join(a.out, f'ensemble_{first}{tag}.json')))
    best, res = d['chosen'], d['results']
    names = list(dict.fromkeys([best, 'chameleon', f'{first} argmax']))
    funcs = {}
    for n in names:
        if n == 'chameleon':
            funcs[n] = lambda x: x[1]
        elif n.endswith(' argmax'):
            funcs[n] = (lambda b: lambda x: argmax6(x[2][b]))(n[:-len(' argmax')])
        else:
            w, b = n.split(' ', 1)
            funcs[n] = (lambda w, b, tau: lambda x: decode(mix(w, x[0], x[2][b]), tau=tau))(float(w[2:]), b, res[n]['tau'])
    a.baselines_list = sorted({n[:-len(' argmax')] if n.endswith(' argmax') else n.split(' ', 1)[1]
                               for n in names if n != 'chameleon'})
    ids = [str(i) for i in np.load(cache(a.results, CHAM, SPLITS['full'][0]))['ids']]     # photos() order
    cms = {n: {} for n in names}
    w_b = None if best == 'chameleon' or best.endswith(' argmax') else (float(best.split(' ', 1)[0][2:]), best.split(' ', 1)[1])
    mixed = []                                                    # the chosen mix's probabilities, for the router
    for i, x in zip(ids, photos(a, 'full')):
        for n, f in funcs.items():
            cms[n][i] = confusion(f(x), x[3])
        if w_b:
            mixed.append(np.round(np.clip(mix(w_b[0], x[0], x[2][w_b[1]]), 0, 1) * 255).astype(np.uint8))
    fn = lambda c: summarize(c, NAMES, WET['floodnet'])['miou']            # noqa: E731
    bad = set(errors('test'))
    out = dict(chosen=best, B=B, label_errors=sorted(bad & set(ids)))
    for subset, use in (('all', ids), ('without_label_errors', [i for i in ids if i not in bad])):
        vals = {n: boot(cms[n], use, fn, B, np.random.default_rng(0)) for n in names}      # same resamples
        out[subset] = dict(n=len(use), models={n: v[0] for n, v in vals.items()}, diff={})
        for other in names[1:]:
            dd = vals[best][1] - vals[other][1]
            out[subset]['diff'][other] = dict(value=vals[best][0]['value'] - vals[other][0]['value'],
                                              lo=float(np.percentile(dd, 2.5)), hi=float(np.percentile(dd, 97.5)))
    if w_b:
        out['routing'] = route_choice(a, best, res[best]['tau'], ids, mixed, first, B, tag)
    json.dump(out, open(os.path.join(a.out, f'ensemble_{first}{tag}_paired.json'), 'w'), indent=1)
    md = [f'# The registered product-model choice on the FloodNet full test (paired bootstrap, {B} resamples)', '',
          f'Chosen on val30 + confirm100: **{best}** (ensemble_{first}{tag}.md). Same photo resamples for every model.',
          '', '| photos | model | mIoU [95 % CI] | chosen − model [95 % CI] |', '|---|---|---|---|']
    for subset in ('all', 'without_label_errors'):
        o = out[subset]
        for n in names:
            m, df = o['models'][n], o['diff'].get(n)
            md.append(f"| {subset.replace('_', ' ')} ({o['n']}) | {n} | {m['value']:.3f} [{m['lo']:.3f}, {m['hi']:.3f}] | "
                      + (f"**{df['value']:+.3f} [{df['lo']:+.3f}, {df['hi']:+.3f}]**" if df else '–') + ' |')
    for key, r in out.get('routing', {}).items():
        md += ['', f"Routing (router v3, published gate 0.3, lam 5) on {key} ({r['n']} photos), the router reading the "
               "mix's probabilities:", '', '| metric | chosen | Chameleon | chosen − Chameleon | baseline | chosen − baseline |',
               '|---|---|---|---|---|---|']
        for m in ('stranded_f1', 'false_safe'):
            x = r[m]
            md.append(f"| {m.replace('_', ' ')} | {_f3(x['chosen'])} | {_f3(x['chameleon'])} | **{_fd(x['vs_chameleon'])}** | "
                      f"{_f3(x['baseline'])} | **{_fd(x['vs_baseline'])}** |")
    open(os.path.join(a.out, f'ensemble_{first}{tag}_paired.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='results/kaggle_v2/rr')
    ap.add_argument('--baselines', default='results/baselines')
    ap.add_argument('--baseline', default='baseline_deeplabv3_r50_50shot_s0', help='comma list of baseline runs')
    ap.add_argument('--choose_on', default='val30', help="'val30' or 'val30,confirm100' (protocol)")
    ap.add_argument('--confirm_split', default=None, help='test only: stand-in split file for confirm100')
    ap.add_argument('--baselines_only', action='store_true',
                    help='candidates = the baselines (argmax, val30-tuned) only: their choice by the same rule before '
                         'Chameleon has confirm100 predictions (Phase 2)')
    ap.add_argument('--out', default='results/baselines/report')
    ap.add_argument('--paired', action='store_true', help='the protocol choice on the full test, paired bootstrap')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    a.baselines_list = a.baseline.split(',')
    if a.paired:                                  # --baselines_only: the registered baseline-only choice (CPU-only product)
        tag = '_choice_baselines' if a.baselines_only else '_choice'
        a.baselines_only = False                  # the comparison still needs Chameleon's predictions
        return paired_report(a, tag=tag)
    choose = a.choose_on.split(',')
    protocol = choose != ['val30']
    keys = list(dict.fromkeys(['val30'] + choose + list(REPORT)))
    missing = [k for k in keys if photos(a, k) is None]
    if set(missing) & set(choose):
        sys.exit(f'no Chameleon / baseline caches for {missing} (confirm100 comes with the Phase 2 curve session)')
    # candidates: name -> function(photo tuple) -> class map
    cands, info = {}, {}
    if protocol and not a.baselines_only:
        cands['chameleon'] = lambda x: x[1]
        info['chameleon'] = dict(labels=80, kind='reference chain (guided filter, tau, SAM)')
    for b in a.baselines_list if protocol else a.baselines_list[:1]:
        if protocol:
            cands[f'{b} argmax'] = (lambda b: lambda x: argmax6(x[2][b]))(b)
            info[f'{b} argmax'] = dict(labels=50, kind='own argmax')
        val = list(photos(a, 'val30'))
        for w in ((0.0,) if a.baselines_only else WS):
            S = PS.Scorer([mix(w, c, p[b]) for c, _, p, _ in val], [g for *_, g in val], 6)
            tau, rv = PS.tune_tau(S)
            S.close()
            name = f'w={w} {b}'
            cands[name] = (lambda w, b, tau: lambda x: decode(mix(w, x[0], x[2][b]), tau=tau))(w, b, tau)
            info[name] = dict(labels=80, kind='mix, val30-tuned tau', w=w, tau=[float(t) for t in tau], val30_tuned=rv['miou'])
    res = {name: dict(info[name]) for name in cands}
    for k in keys:
        if k in missing:
            continue
        cms = {name: np.zeros((6, 6), np.int64) for name in cands}
        for x in photos(a, k):
            for name, f in cands.items():
                cms[name] += confusion(f(x), x[3])
        for name, cm in cms.items():
            r = summarize(cm, NAMES, WET['floodnet'])
            res[name][k] = dict(miou=r['miou'], drivable_precision=r['drivable_precision'], cm=cm.tolist(),
                                **{n: r[f'iou_{n}'] for n in NAMES})
    for name in cands:
        if protocol:
            pooled = sum(np.array(res[name][k]['cm']) for k in choose)
            res[name]['choice_score'] = summarize(pooled, NAMES, WET['floodnet'])['miou']
        print(name, {k: round(v['miou'], 4) for k, v in res[name].items() if isinstance(v, dict) and 'miou' in v}, flush=True)
    if protocol:
        best = choose_best(list(cands), {n: res[n]['choice_score'] for n in cands}, {n: info[n]['labels'] for n in cands})
    else:
        best = max((n for n in cands), key=lambda n: info[n]['val30_tuned'])
    tag = '' if not protocol else '_choice_baselines' if a.baselines_only else '_choice'
    if protocol:                    # each baseline's val30-tuned decode (w = 0), for tiers.py / the viewer (load_chosen)
        os.makedirs(os.path.join(a.baselines, 'decode'), exist_ok=True)
        for n in cands:
            if n.startswith('w=0.0 '):
                json.dump(dict(run=n[len('w=0.0 '):], chosen=dict(tau=info[n]['tau']),
                               rule='per-class thresholds tuned on val30 (decode_tune rule; src/ensemble.py)'),
                          open(os.path.join(a.baselines, 'decode', f"{n[len('w=0.0 '):]}.json"), 'w'), indent=1)
    json.dump(dict(baselines=a.baselines_list, choose_on=choose, chosen=best, results=res),
              open(os.path.join(a.out, f'ensemble_{a.baselines_list[0]}{tag}.json'), 'w'), indent=1)
    cols = ([f'{"+".join(choose)} (choice)'] if protocol else ['val30 (tuned)']) + ['eval100', 'full test']
    who = ', '.join(a.baselines_list) if a.baselines_only else f'Chameleon, {", ".join(a.baselines_list)}'
    md = [f'# Product-model candidates ({who}); choice on {" + ".join(choose)}', '',
          '| candidate | labels | ' + ' | '.join(cols) + ' | ' + ' | '.join(NAMES) + ' (full test) | drv P |',
          '|' + '---|' * (2 + len(cols) + len(NAMES) + 1)]
    for n in cands:
        r, full = res[n], res[n].get('full', {})
        first = r['choice_score'] if protocol else r['val30_tuned']
        md.append(f"| {n}{' **(choice)**' if n == best else ''} | {info[n]['labels']} | {first:.3f} | "
                  f"{r.get('eval100', {}).get('miou', float('nan')):.3f} | **{full.get('miou', float('nan')):.3f}** | "
                  + ' | '.join(f'{full.get(x, float("nan")):.3f}' for x in NAMES) + f" | {full.get('drivable_precision', float('nan')):.3f} |")
    md += ['', 'w = 1 is Chameleon without SAM (its reference chain with SAM is the "chameleon" row); w = 0 the baseline '
           'with val30-tuned thresholds.' + (' Choice: highest mIoU of the confusion summed over the choice splits.'
                                              if protocol else ' Choice: w with the best tuned val30 score.')]
    open(os.path.join(a.out, f'ensemble_{a.baselines_list[0]}{tag}.md'), 'w').write('\n'.join(md) + '\n')
    print('\n'.join(md))


if __name__ == '__main__':
    main()
