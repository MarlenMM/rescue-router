# Model Card: Rescue Router Flood Mappers and Router v3

## Models in the Viewer

**Chameleon is the default on both datasets.** The model switch selects a three-seed DeepLabV3-ResNet50
ensemble with flipped views on either dataset. Browser uploads run LR-ASPP-MobileNetV3 locally via ONNX
Runtime Web. The [Phase 2 study](experiments/phase2/PROTOCOL.md) records the pre-registered comparisons
between Chameleon and the supervised baselines.

| FloodNet, Full Test (448 Photos) | DeepLabV3 Ensemble (Switch) | Chameleon (Default) |
|---|---|---|
| Architecture | 3 × DeepLabV3-ResNet50 (COCO-pretrained), training seeds 0–2, test-time flips averaged | Chameleon generalist + bias / matching-module fine-tune, SAM ViT-B building outlines |
| Labelled photos | 50 training + 30 tuning (thresholds) | 50 training + 30 tuning (checkpoint, thresholds, filters) |
| mIoU [95% CI] | **0.617** [0.583, 0.652] (paired vs Chameleon +0.110 [+0.079, +0.144]) | 0.507 [0.474, 0.538] |
| IoU by class (clear road, flooded road, flooded building, dry building, water) | 0.716, 0.488, 0.705, 0.610, 0.566 | 0.662, 0.307, 0.594, 0.498, 0.472 |
| Stranded-house F1 (router v3) | 0.817 | 0.752 |
| False-safe rate (truck predicted, labelled-map router disagrees) | **0.068** (60/888) | 0.111 (105/949) |
| Labelled-map agreement for confident truck predictions (eval100) | 99.4% (359/361) | 100% (208/208) |
| Hardware, time per photo | CPU, about 12× one network | GPU (T4), ~17 s |
| Stability (5 training runs at 50 photos, both with thresholds tuned on the same 30 photos, eval100) | single network 0.555 ± 0.014 | 0.487 ± 0.054 |

The first three metrics use all 448 test photos. The confident tier requires truck access under both routing
settings. Rates describe agreement on labelled scenes with the automatic entry and default costs; they are
not predictions of physical safety for individual houses.

On **RescueNet**, the 20-shot Chameleon model scored 0.421 mIoU on 100 test photos and the DeepLabV3 ensemble
scored 0.373 (paired difference −0.048 [−0.083, −0.014]; see [the RescueNet ensemble check](experiments/rescuenet_ensemble.py)).
On the full RescueNet test the ensemble (0.395) and the one-recipe Chameleon trained on the same 20 photos
(0.396) were level (−0.001 [−0.019, +0.017]). Across three support draws, the unified Phase 2 recipe gave
0.439 ± 0.037 for Chameleon (20 support + 30 tuning photos) and 0.396 ± 0.013 for a single DeepLabV3
(20 support + 30 tuning photos; 0.388 ± 0.008 without tuning). At the same total label budget, a 50-photo
DeepLabV3 scored 0.479, using 30 additional photos from the support order while excluding the tuning set.

For saved scenes the same houses and automatic entry point come from human labels on both maps. The reference
runs the same router on human pixel labels; neither the route nor actual access has been verified in the
field. The normal and cautious off-road wetness thresholds are 0.30 and 0.05 for FloodNet, and 0.20 and 0.15
for RescueNet.

## In-Browser Model ("Try Your Own Drone Photo")

LR-ASPP-MobileNetV3 (torchvision, COCO-pretrained, 13 MB), fine-tuned on the same 50 labelled FloodNet photos
plus pseudo-labels for the 1,395 other FloodNet training photos (keeping pixels where the 50-photo DeepLabV3
teacher reached at least 90% confidence; no evaluation photo is included). Full FloodNet test: mIoU 0.609
with argmax, 0.601 with thresholds tuned on the 30 tuning photos (the pre-registered rule selected the tuned
decode on val30 + confirm100). Exported to ONNX with normalisation and softmax inside the graph
(`src/export_onnx.py`); the [saved export check](app/models/floodnet_lraspp.json) records a maximum absolute
probability difference of 9.4 × 10⁻⁶ against PyTorch across three test photos. The viewer builds the routing
scene from its output in JavaScript (`app/js/scenebuild.js`), verified array for array against the Python
pipeline in CI. An uploaded photo has no labels, so its houses and entry point are derived from the model's
own map, and the photo never leaves the browser.

## Chameleon Pipeline Details

- **Segmentation:** [Chameleon](https://github.com/GitGyun/chameleon) (Kim et al., ECCV 2024), using its
  pretrained generalist checkpoint (`generalist.ckpt`, 2.97 GB), fine-tuned on 50 labelled FloodNet drone
  photos for five per-pixel channels: clear road, flooded road, flooded building, dry building and water
  (everything else = "other"). Only Chameleon's bias terms and its matching module's temperature and
  layer-norm tensors are updated (Chameleon's stage-1 adaptation recipe; the saved checkpoint is ~5 MB on top
  of the generalist). Building outlines are then refined by
  [SAM ViT-B](https://github.com/facebookresearch/segment-anything) (Apache-2.0), which redraws boundaries
  without altering predicted classes.
- **Routing:** router v3 (`src/router.py`, JS port `app/js/router.js`, verified against Python status, tier,
  cost and ETA fixtures): truck on dry roads (and dry yards at 4× cost where water probability is < 0.30),
  boat across water, then the final stretch on foot, with no return to a vehicle; enforces vehicle widths,
  parked-car gap closing, tree-canopy boat gaps and corner clearance. Output per house: truck / boat / on
  foot / no route, plus a confidence tier for truck houses (re-solved with a cautious off-road gate of 0.05).

## Training and Tuning Data for FloodNet Chameleon

| Use | Photos | Source |
|---|---|---|
| Fine-tuning (support set) | 50 (`supports/floodnet_stratified_s0.txt`, first 50) | FloodNet train |
| Checkpoint schedule, weight average, decode thresholds, guided filter, SAM mode, router gates | 30 (`splits/floodnet_val_tune30.txt`) | FloodNet val |

An earlier [paired adoption rule](src/chameleon_refinement_test.py) required a statistically positive paired gain on
the full FloodNet test before replacing the initial Chameleon checkpoint. Phase 2 later pooled 100 additional
validation photos (`splits/floodnet_val_confirm100.txt`) with the original 30 to select routing gates and
model combinations; those 100 photos were disjoint from Chameleon's training and tuning sets.

Recipe: 1,000 steps, cosine lr 1e-3, batch 2, fp16, 384-px crops of 768×576 photos, weight average of steps
750 and 1,000 ([`experiments/phase2/PROTOCOL.md`](experiments/phase2/PROTOCOL.md), "Fixed recipe").
Prediction: 6 overlapping 384-px tiles, 17 s per photo on a T4 GPU.

## Chameleon Results (448 FloodNet Test Photos Unless Noted, 95% Bootstrap CIs)

| Metric | Value |
|---|---|
| mIoU, final decode (guided filter → val30-tuned thresholds → SAM) | **0.507** [0.474, 0.538] |
| mIoU, thresholds from the 50 training labels only (no tuning labels) | 0.468 |
| mIoU, plain threshold 0.5 | 0.278 |
| Per-class IoU (final): clear road / flooded road / flooded building / dry building / water | 0.662 / 0.307 / 0.594 / 0.498 / 0.472 |
| PSPNet trained on all 1,445 labelled photos ([FloodNet preprint, Table 4](https://arxiv.org/pdf/2012.02951#page=7), five-class mean) | 0.848 |
| Houses cut off by road, F1 (router on prediction vs router on labels) | 0.752 [0.629, 0.851] |
| **False-safe rate** (shown truck-reachable, not truck-reachable on labels) | **0.111** [0.054, 0.176] |
| Labelled-map agreement for confident truck predictions (eval100, 208 houses) | 100% |
| RescueNet (Hurricane Michael), 20-shot model, eval100 mIoU / stranded F1 | 0.421 / 0.818 |
| **Same 50 photos, DeepLabV3-ResNet50 (COCO), no tuning labels**: mIoU / stranded F1 / false-safe rate | **0.581** / 0.813 / 0.081 |
| Sensitivity check excluding 11 label-error test photos (`splits/floodnet_label_errors.tsv`): Chameleon false-safe / stranded F1 | 0.071 / 0.806 (DeepLabV3: 0.036 / 0.870) |

The single DeepLabV3 network trained on the same 50 photos achieved higher mIoU and cut-off F1 and a lower
false-safe rate than Chameleon on the full test. The final row separately quantifies sensitivity to dataset
labelling errors.

**Phase 2 Summary (pre-registered, [`experiments/phase2/PROTOCOL.md`](experiments/phase2/PROTOCOL.md)).**
- **Validation check (F2).** Chameleon mIoU moved from 0.519 on val30 to 0.502 on confirm100 (0.516 to 0.499
  before the SAM step), within the pre-registered 0.030 drop limit; this check cannot rule out overfitting.
- **Training variance (A3, eval100).** Five 50-photo runs with the fixed recipe (support draws 0–2, training
  seeds 0–2) gave 0.487 ± 0.054; the reference run scored 0.519 on this subset, and one seed scored 0.396
  (normal training curve). The five matching DeepLabV3 runs gave 0.555 ± 0.014, leading in every run
  (+0.032 to +0.152). Both models used thresholds tuned on the same 30 photos.
- **Learning curve with a unified recipe (full tests, DeepLabV3 − Chameleon; Chameleon also tuned on 30 labels).**
  FloodNet 1 / 5 / 10 / 20 photos: −0.122 / −0.023 / −0.020 (inconclusive) / +0.028. RescueNet 5 / 10 photos:
  −0.008 (inconclusive) / −0.023; 20 photos, with both models tuned on the same 30 photos: −0.006 (draw 0,
  inconclusive), −0.064 and −0.057 (draws 3 and 4); 50 photos: +0.060 (eval100). Intervals spanning zero are
  inconclusive. Under equal total label budgets, the RescueNet baseline trained on 30 additional support photos
  and led at the compared budgets; that comparison does not isolate the causal effect of tuning photos. The
  reference RescueNet 20-shot run (0.421 on eval100) used a longer schedule with val30 checkpoint selection; the
  unified recipe gave 0.358 on draw 0 (0.420 ± 0.056 across three draws).
- **Product-model choice (registered rule on val30 + confirm100).** A 50/50 probability mixture of Chameleon
  and self-trained DeepLabV3 with flips (full test mIoU 0.591 [0.556, 0.627], stranded F1 0.844, false-safe
  rate 0.052 [0.015, 0.107]). Under the CPU-only restriction, the three-seed DeepLabV3 ensemble with flips
  was selected (mIoU 0.617 [0.583, 0.652], false-safe rate 0.068). Paired differences (mixture minus CPU
  ensemble) were inconclusive for mIoU (−0.026 [−0.053, +0.001]), F1 (+0.027 [−0.023, +0.103]) and false-safe
  rate (−0.015 [−0.059, +0.015]). Re-selecting FloodNet routing gates on val30 + confirm100 retained 0.30 and 0.05.

The [web viewer](https://marlenmm.github.io/rescue-router/) displays all 200 saved test scenes under either
model (Chameleon or the DeepLabV3 ensemble), each with its own statuses, confidence tiers and measured
false-safe rate, and highlights houses where the two models disagree.

## Intended Use

Research and evaluation: quantifying how far few-shot adaptation reaches on a new disaster, and demonstrating
what a routing layer built on top of pixel segmentation requires (vehicle clearances, confidence tiers and
explicit uncertainty).

**Not for operational rescue decisions.** In particular:
- On FloodNet the labelled-map router disagreed with roughly one in nine Chameleon truck predictions (11.1%),
  or about one in fourteen (7.1%) after setting aside 11 test photos with dataset labelling errors (dry lawns
  and river banks marked as water; 42 of Chameleon's 105 false-safe houses lie in two such photos). In most
  remaining errors, the route crosses water the model left unlabelled. Even the confident tier can miss
  errors; see [house 1 on photo 7595](https://marlenmm.github.io/rescue-router/#s=floodnet_7595&mo=b&h=1).
- Shallow or muddy water classified as dry ground is the highest-risk error; flooded road is the weakest
  class (0.307 IoU for Chameleon, 0.488 for DeepLabV3 ensemble).
- Models were adapted on Hurricane Harvey nadir drone imagery (Texas, 2017). On unseen OpenAerialMap crops
  (Vijayawada, India; Jamaica), Chameleon detected floodwater reliably but missed most flat or damaged roofs
  ([`demo/uploads/README.md`](demo/uploads/README.md)), whereas the same-budget baseline detected roofs more
  reliably while misreading parts of a flooded street as clear road. Under zero-label transfer from FloodNet
  to RescueNet (Hurricane Michael), both models scored poorly on shared super-classes (mean IoU 0.223 vs
  0.226; water 0.10).
- Travel times and distances depend on assumed speeds and ground scale. Uploaded photos use FloodNet's scale.
- The "labelled map" reference runs the same router on human pixel annotations rather than field-verified access.

## Ethics and Data

Public disaster-response datasets (FloodNet CDLA-Permissive-1.0, RescueNet figshare CC0) covering terrain
and structures. See [`DATA.md`](DATA.md).
