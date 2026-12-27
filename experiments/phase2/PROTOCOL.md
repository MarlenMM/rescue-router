# Phase 2 Protocol (Pre-Registered Before Any Phase 2 GPU Run)

First version 14 October 2026; Amendment 1, 14 October; Amendments 2 and 3, 15 October; Amendments 4 and 5,
16 October. First GPU session: 16 October 2026, 08:41 KST.

Written before the runs so that no experimental choice depends on their results. Procedural changes occurring
after runs began are logged in the Deviation Log with their reasons. Compute budget: dual-T4 GPU sessions
(30 h/week quota).

**Reading guide:** Sections were added sequentially prior to any Phase 2 GPU run; where sections differ, the
later amendment governs: "Router Parameters" and "Model Choice", followed by **Amendment 1** (full-test curve,
RescueNet 5/10 shots, lean variance design, self-trained and compact baseline candidates, decode floor, label
errors). Superseded clauses are marked "→ amendment 1". **Amendment 2** is procedural (pinned container image,
prediction parity check, baseline draw seeds). **Amendment 3** adds two product-model candidates: three-seed
baseline ensembles without and with test-time flips. **Amendment 4** moves RescueNet 5–20 shots to the full
test set (+41 min quota). **Amendment 5** adds two clean RescueNet 20-shot support draws (draws 3–4,
replacing draws 1–2 which overlapped val30) and schedules RescueNet first within each GPU lane.

## Questions

| ID | Question | Design |
|---|---|---|
| A3 | How much does the 50-shot result vary across training seeds and 50-photo support draws? | 3 seeds × 3 support draws (reference Chameleon is seed 0, draw 0): 8 new runs on eval100 → amendment 1: 4 runs (draws 1–2 at seed 0; seeds 1–2 at draw 0) |
| A4 | Learning curve and RescueNet under **one** unified recipe (prior curve mixed recipes) | 1/5/10/20/100 shots + RescueNet 20/50 under the fixed recipe below, tag `p2` → amendment 1: + RescueNet 5/10; 1–20 shots on full test |
| A5 | Same-label-budget supervised baseline | DeepLabV3-ResNet50 on identical training photos (`src/baseline_seg.py`, run locally on Apple MPS without GPU quota) |
| F1 | What do the 30 tuning labels contribute? | Every run decoded with label-free prior-matched thresholds (`src/prior_decode.py`) alongside val30-tuned thresholds |
| F2 | Is val30 over-fitted? | Reference Chameleon evaluated on `floodnet_val_confirm100` (100 validation photos disjoint from val30) |

## Fixed Recipe (Reference Chameleon Model)

Training: `finetune.py --shot k --n_steps 1000 --amp fp16 --grad_ckpt --freeze_rest --defer_val --val_every 250
--snap_from 750 --chunk 1 --channel_chunk 1 --gbs 2` (cosine lr 1e-3); snapshots saved at steps 750 and 1,000,
and their weight average (`src/avg_ckpt.py`) forms the run checkpoint. Prediction: fp16, 384-px tiles, stride
192. Decode (CPU, `src/run_decode.py`): guided filter (r = 2, ε = 1e-3) → per-class τ tuned on val30 by
coordinate ascent under drivable-precision floor 0.567 (→ amendment 1 item 5: `min(0.567, own τ=0.5 value)`)
→ SAM ViT-B grow. RescueNet uses its standard decode rule (`src/decode_tune.py`: τ + building vote), without
SAM. At 100 shots, training uses the first 100 support photos and prediction uses the first 50 (`--eval_shot 50`,
as 100 supports exceed T4 inference memory).

## Runs and Compute Cost

Measured T4 timing: 2.6 s/step; 17 s/photo at 50 supports. **Updated by Amendment 1 below** (FloodNet 1–20
shots on full test + RescueNet 5/10; `var` reduced to 4 runs in an L design).

| Session | Runs | Initial Quota Estimate |
|---|---|---|
| `var` | 50 shots, (seed, draw) ∈ {0,1,2}² minus (0,0): train + val30 + eval100 | ~5.6 h |
| `curve` | FloodNet 1/5/10/20 (`p2`), 100 (`p2`, eval_shot 50), RescueNet 20/50 (`p2`); reference Chameleon on confirm100 | ~4.2 h |

Execution order: `curve` first (provides F2 and the unified learning curve A4), then `var`. Before each launch,
a dry-run preflight on synthetic inputs must pass and the code commit is frozen. After each session downloads,
`src/run_decode.py --sam` runs per FloodNet model followed by `src/phase2_report.py --routing`.

## Evaluation

- **val30:** threshold tuning only (as before). **eval100:** common reporting split across all runs (paired
  by photo). **confirm100:** F2 validation check (→ also router gate, tier and model selection below).
  **Full test:** held out from Phase 2 selection → amendment 1: 1–20-shot curve runs and the chosen product
  model are evaluated on the full test, paired photo by photo against baselines.
- Metrics per run: mIoU (τ = 0.5 / label-free / tuned / tuned + SAM), per-class IoU, drivable precision,
  stranded-house F1 and false-safe rate (router v3, eval100).
- A3: mean ± sd across runs, separated by support draw (seed 0) and training seed (draw 0) (`src/phase2_report.py`).
  The reference run's position in that distribution is reported unmodified (it was not selected among seeds).
- A4: one run per shot count, with A3 quantifying run-to-run variance at 50 shots.
- Every completed run is reported regardless of outcome; runs failing for infrastructure reasons (OOM or
  session interruption) may be retried once, otherwise logged as failed.

## Allowed Decisions

1. **Reporting:** A3 variance replaces single-run caveats; A4 replaces the mixed-recipe curve; A5 provides the
   like-for-like supervised comparison; F1 quantifies the label-budget contribution of tuning photos.
2. **Reference Chameleon model:** unchanged by Phase 2 replicates (seeds and draws are variance replicates,
   not candidate architectures). Any model replacement requires its own pre-registered rule.
3. **F2 check:** if reference Chameleon's confirm100 mIoU drops by more than 0.030 below its val30 score
   (0.516), all val30-based claims are flagged as potentially optimistic.

## Router Parameters (Added Before Any confirm100 Prediction)

val30 alone cannot discriminate off-road gates: it contains 52 stranded houses and every gate from 0.30 upward
yields the same stranded F1 (0.980). Once `curve` generates confirm100 predictions for Chameleon, the off-road
gate is re-selected on `val30 ∪ confirm100` (130 photos pooled) from `{none, 0.5, 0.3, 0.2, 0.15, 0.1}` by
maximum stranded F1 (a tie including 0.3 retains 0.3; otherwise the tied gate with the lowest false-safe rate)
and replaces 0.3 only if its false-safe rate does not increase; results are then reported on eval100 and full
test with paired bootstrap (`src/router_sweep.py --splits val30,confirm100,eval100`). The cautious tier gate
is re-selected on `val30 ∪ confirm100` by the same rule (largest gate with ≥ 99% confident-truck precision,
`src/tiers.py`). F2 segmentation remains unaffected because confirm100 is never used to tune decode thresholds.
Excluded non-candidates (measured on `results/routing/router_sweep/`, not included in this repository):
Platt-calibrated wetness (no change on eval100) and off-road distance caps (false-safe 0.119 → 0.010 at the
cost of stranded F1 0.819 → 0.658, a trade-off already provided by the confident tier).

## Model Choice (Added Before Any Phase 2 GPU Run, After A5)

The same-budget supervised baseline (DeepLabV3-ResNet50 on the same 50 photos, no tuning labels) outperformed
reference Chameleon on the full FloodNet test: mIoU 0.581 vs 0.507 (paired +0.074 [+0.045, +0.108]; +0.068
excluding 14 test photos overlapping support flights), stranded F1 0.813 vs 0.752 (+0.060 [+0.015, +0.115]),
false-safe rate 0.081 vs 0.111 (−0.030 [−0.053, −0.012]). Because val30 ranked them in reverse (0.470 vs
0.516; confirm100 baseline 0.546), val30 alone cannot choose between models. Once `curve` generates confirm100
predictions for Chameleon, the product model—Chameleon, baseline, or their probability mixture
`w ∈ {0, 0.25, 0.5, 0.75, 1}` (`src/ensemble.py`)—is chosen on `val30 ∪ confirm100` by mIoU under the
drivable-precision floor and evaluated on the full test via paired bootstrap. The baseline learning curve
(5/10/20/100/all 1,445 photos) and support draws run locally on Apple MPS to identify where few-shot
adaptation wins.

## Amendment 1 (Pre-Run)

Following A5, the central questions are where Chameleon leads (very low label counts or a second disaster) and
whether the supervised baseline's advantage persists across support draws. Changes (reducing combined GPU
quota from 9.8 h to 8.6 h, splitting two GPU lanes evenly, and running confirm100 prediction first):

1. **curve:** FloodNet 1/5/10/20-shot `p2` runs predict the full 448-photo test set rather than eval100 so
   every shot count is paired on full test; eval100 caches are sliced bit-identically on CPU
   (`src/subset_cache.py`). RescueNet **5 and 10** shots (`p2`) are added to cover the low-label regime on
   the second disaster (+3.3 h T4; +1.7 h wall-time quota on 2×T4).
2. **var:** A lean "L" design replaces the 3×3 grid: support draws 1 and 2 with seed 0, plus seeds 1 and 2
   with draw 0 (4 runs, 2.9 h quota instead of 5.6 h). Reported as mean ± sd over the three draws (seed 0)
   and three seeds (draw 0), each sharing the reference (0, 0) run, paired by draw with baseline runs.
3. **Baseline partners (local MPS):** RescueNet 5/10/20/50 shots, FloodNet 1 shot, and FloodNet 50-shot seeds
   1 and 2 on draw 0 under the identical fixed recipe (`src/baseline_seg.py`).
4. **Additional product-model candidates** under the same `val30 ∪ confirm100` selection rule
   (`src/ensemble.py --choose_on val30,confirm100`, reported on full test with paired bootstrap):
   - **Self-trained baseline:** teacher = 50-shot draw-0 DeepLabV3; pseudo-labels on the 1,395 unlabelled
     FloodNet training photos (`src/baseline_pseudo.py`: 4-flip average, keeping pixels with confidence ≥ 0.90,
     ignoring the rest); student trained from COCO weights for 3,000 steps of 8 labelled + 8 pseudo-labelled
     crops (`--bs 8 --accum 2 --pseudo_frac 0.5`). Uses no additional human labels.
   - **Test-time flips** (4-view average) of plain and self-trained baselines.
   - **Compact models** for CPU and browser deployment (DeepLabV3-MobileNetV3, LR-ASPP-MobileNetV3), trained
     with the same 50 labels and pseudo-labels; eligible under the same selection rule and otherwise reported
     for the speed/accuracy trade-off.
   No hyperparameters are tuned on labelled validation data; all settings are fixed prior to training.
5. **Decode floor for few-shot runs:** The fixed-recipe floor of 0.567 drivable precision exceeds what 1–20
   shot models achieve at τ = 0.5 (1-shot 0.06, 5-shot 0.56, 10-shot 0.51, 20-shot 0.42), which would reject
   every threshold update and artificially penalise low-shot Chameleon. The floor is therefore set to
   `min(0.567, own τ=0.5 val30 drivable precision)` (`src/run_decode.py`): unchanged at 0.567 for 50-shot runs,
   matching `decode_tune.py` for lower-shot runs.
6. **FloodNet label errors:** 11 test photos and 2 validation photos (val30 7769, confirm100 7762) mark dry
   lawns or river banks as water (`splits/floodnet_label_errors.tsv`, `src/label_audit.py`: visual audit of
   images and ground truth only). Full-test and eval100 metrics are reported on all photos (primary) and
   excluding these photos (secondary); all selection rules retain all photos as pre-registered.
7. **Confidence tier fallback when no gate reaches 99%:** If no pure off-road wetness gate achieves ≥ 99%
   confident-truck precision on `val30 ∪ confirm100`, candidates are expanded with off-road reach limits
   `R ∈ {40, 20, 10}` m from predicted roads; among candidates reaching ≥ 99% precision, the one yielding the
   most confident houses is selected (`src/tiers.py --reach`). This affects only the confidence badge, not
   route statuses or stranded F1. Added after the baseline's gate-only sweep had been seen, in which no gate
   reached 99%.

## Amendment 2 (Procedural, Pre-Run)

1. **Environment parity.** GPU sessions pin the exact container image used for the reference Chameleon runs
   and execute `src/env_check.py` on the first three photos of `floodnet_test_full_part1` before training,
   aborting automatically if 4×4 block-mean differences against the reference cache exceed max 8/255 or mean
   1/255 (cross-device repeatability stays within 2/255). An aborted session is logged as an infrastructure
   failure rather than an experimental result.
2. **Baseline support draws:** 50-shot support draws 1 and 2 run with training seed 0
   (`--seed 0 --support_seed d`, mirroring Chameleon's L design) rather than `seed = draw` (an earlier
   interrupted local run with `seed = draw` was discarded prior to evaluation). Local baseline jobs run
   through `src/job_queue.py` so interrupted runs resume cleanly from checkpoints.
3. No runs, recipes, splits or decision rules change.

## Amendment 3 (Pre-Run)

**Additional product-model candidates** under the same `val30 ∪ confirm100` mIoU rule (ties broken by fewer
labels, then simpler model; evaluated on full test with paired bootstrap):
- **Three-seed ensemble** `baseline_deeplabv3_r50_50shot_s0_ens3`: mean softmax of the three 50-shot draw-0
  DeepLabV3 baselines (seeds 0, 1, 2), decoded by argmax (`src/baseline_avg.py`).
- **Three-seed ensemble with flips** (`…_ens3_tta`): four-view flip average per member, then mean across seeds.

Both use zero additional labels and zero validation tuning at ~3× single-model CPU inference time (~1.4 s per
photo without flips). In tie-breaking (`src/ensemble.py`, `candidate_order`), ensembles rank as more complex
than single models: plain ResNet-50, ResNet-50 + flips, self-trained, self-trained + flips, compact models,
then seed ensembles.

## Amendment 4 (Pre-Run)

**RescueNet 5, 10 and 20 shots (`curve`) evaluate the full 450-photo RescueNet test set** instead of eval100,
matching Amendment 1 on FloodNet (eval100 sliced on CPU via `src/subset_cache.py --dataset rescuenet`).
RescueNet 50 shots remains on eval100 (17 s/photo). Added cost: +80 T4 minutes (+41 min quota on 2×T4).
On the baseline side, cross-disaster transfer partners are added: DeepLabV3 initialised from the FloodNet
50-shot baseline and fine-tuned on 5/10/20 RescueNet photos (`ft50`, reported explicitly with its 50 FloodNet
labels alongside the plain COCO-pretrained baseline).

For equal total label comparisons, baseline partners at `k + 30 = 35, 40, 50, 80` RescueNet photos (nested
supports, val30 excluded) are reported next to Chameleon `k` (+ 30 tuning) in `src/curve_figure.py`
(`curve_total.png`); no selection decision depends on them. The equal-total-label comparison was added after
the first RescueNet point showed that Chameleon's lead at 20 photos came from its 30 tuning photos.
Label-free (k-label prior-matched) decodes are also reported for RescueNet (`baseline_report.label_free_tau`,
applied to raw probabilities because RescueNet uses no guided filter).

## Amendment 5 (Pre-Run)

1. **RescueNet 20-shot variance draws (`var`):** Because RescueNet 20 shots was the main regime where
   Chameleon led on a single draw, two additional support draws (draws 3 and 4, seed 0, fixed `p2` recipe)
   are evaluated on the full RescueNet test (`rescuenet_20shot_s0_stratified_sup{3,4}_p2`), paired with
   matching DeepLabV3 draws to report three-draw mean ± sd (+91 min quota; total `curve` + `var` ~10.9 h of
   30 h/week).
2. **Clean RescueNet support draws 3 and 4:** Original RescueNet draws 1 and 2 overlapped `rescuenet_val_tune30`
   (8 and 5 photos, as val30 was originally cut outside draw 0 only). Draws 3 and 4 are generated by the same
   stratified ordering (`prep_data.support_order`, seeds 3 and 4) from the pool excluding val30
   (`src/splits_local.py rn_draws`; checksums added to `splits/SHA256SUMS`; original lists untouched).
   `rr.runs.check_supports` enforces zero overlap between training supports and val30/confirm100.
3. **Lane scheduling:** Within each GPU lane, prediction-only jobs run first, followed by RescueNet jobs, then
   remaining runs longest-first so primary open questions finish first if a session terminates early.

## Launch Configuration

- Both **Amendment 4** (+41 min quota) and **Amendment 5** (+91 min quota) were included prior to launch.
- Sessions launched: `curve` (10 job groups, estimated ~6.4 h quota) and `var` (6 job groups, estimated
  ~4.5 h quota), both mounting the reference Chameleon checkpoint (4,999,531 bytes) for parity verification.

## Deviation Log

Every entry is procedural: no registered run, recipe, split, decode or selection rule was altered, and no
experimental metric was inspected before the step it governs.

1. **Sequential launch.** `curve` passed its environment check after 2.9 min (`ENVCHECK PASS: max |diff|
   0.50/255, mean 0.106/255`). Because non-streaming log polling only surfaced the check line on completion,
   `var` launched sequentially after `curve` rather than concurrently; both used the same pinned container
   image and frozen code commit, and `var` passed the identical environment check.
2. **Actual wall times.** `curve` completed in 8.13 h (estimated 6.4 h) and `var` in 5.63 h (estimated 4.5 h),
   with fine-tunes taking 47–63 min and full-test inference 29–65 min on T4 GPUs. Every job group completed
   without failure or skip (`curve` 10/10, `var` 6/6).
3. **Local workstation memory exhaustion during post-processing.** Running 8 parallel `route_eval` workers
   (~4.6 GB each on confirm100) alongside a 7.5 GB MPS baseline training job exhausted 24 GB RAM and swap,
   triggering a reboot. Post-processing resumed cleanly (all 146 router-sweep outputs verified as valid JSON).
   Following this incident, CPU worker pools dynamically cap concurrency against available RAM (`src/rr/mem.py`)
   and `src/memguard.py` pauses the newest heavy local job under memory pressure.
4. **Final five baseline jobs moved from local MPS to CUDA (2×T4).** Jobs `rn35`, `rn40`, `rn80` (Amendment 4
   equal-total-label partners) and `rn20d3`, `rn20d4` (Amendment 5 draws) ran on dual-T4 CUDA using the exact
   same script, recipe, seeds and photos (`rn35` was restarted cleanly from step 0). A same-session device
   control retrained RescueNet 20-shot draw 0 on CUDA vs MPS: full RescueNet test 0.387 vs 0.393, paired
   CUDA − MPS **−0.005 [−0.010, −0.002]** (eval100 −0.008 [−0.018, +0.001]; `experiments/device_control.py`),
   comparable to cross-draw standard deviation (0.008).
5. **Phase 2 report flag.** `rebuild_all.py --only same_budget` initially omitted `--phase2`, which would
   have overwritten Phase 2 pairings; reports were generated with `--phase2 results/phase2/rr`, and
   `src/rebuild_all.py` was updated to pass `--phase2` automatically whenever Phase 2 caches exist.
6. **Reporting additions (no selection impact).** (a) Added paired full-test bootstrap reporting for the
   registered product-model choice (`src/ensemble.py --paired`, all photos and excluding label-error photos,
   plus mixture routing); (b) updated `src/baseline_report.py` to pair each A3 replicate with the exact same
   `(seed, draw)` Chameleon run and report unified per-group mean ± sd (FloodNet 50 on eval100; RescueNet 20
   on full test).
7. **RescueNet cautious tier.** RescueNet has no confirm100 split, so its cautious gate remains at its val30
   value (0.15); the `val30 ∪ confirm100` gate re-selection applies to FloodNet.
