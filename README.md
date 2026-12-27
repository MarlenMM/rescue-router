# Rescue Router

[![CI](https://github.com/MarlenMM/rescue-router/actions/workflows/ci.yml/badge.svg)](https://github.com/MarlenMM/rescue-router/actions/workflows/ci.yml)
[![Live viewer](https://img.shields.io/badge/live%20viewer-marlenmm.github.io%2Frescue--router-0f7a44.svg)](https://marlenmm.github.io/rescue-router/)
[![DeepLabV3 ensemble · FloodNet mIoU 0.617](https://img.shields.io/badge/DeepLabV3%20ensemble-FloodNet%20mIoU%200.617-1a7f37.svg)](#results)
[![Pre-registered study](https://img.shields.io/badge/study-pre--registered-6f42c1.svg)](experiments/phase2/PROTOCOL.md)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-750014.svg)](LICENSE)

**Rescue Router** maps post-disaster flood damage in drone imagery and simulates multi-modal rescue routes by
truck, boat and foot. The study compares few-shot adaptation (**Chameleon**) against standard supervised
fine-tuning (**DeepLabV3-ResNet50**) under matched label budgets, evaluates routing reliability across full
test splits, and ships a static web viewer with local in-browser inference (**LR-ASPP-MobileNetV3** via ONNX
Runtime Web).

**[Open the live viewer](https://marlenmm.github.io/rescue-router/)** · [Try a house by the canal](https://marlenmm.github.io/rescue-router/#s=floodnet_7301&mo=b&h=0) · [See a prediction error](https://marlenmm.github.io/rescue-router/#s=floodnet_7595&mo=b&h=1)

> **Research simulation only. Do not use for rescue decisions.** Routes are compared with a simulation on human
> labels. The datasets do not establish whether a real vehicle can reach a house.

<p align="center">
  <img src="media/hero.webp" width="900" alt="The Rescue Router viewer simulates a trip to one house by truck, then boat, then on foot, on the Chameleon map and on the DeepLabV3 map, then compares the DeepLabV3 map with the labelled map.">
</p>

*FloodNet photo 7590, house 0, with a chosen entry point ([open this trip](https://marlenmm.github.io/rescue-router/#s=floodnet_7590&h=0&e=602,554)).*
The simulated route changes from truck to boat to foot, first on the Chameleon map, then on the DeepLabV3 ensemble
map. The last step compares the DeepLabV3 map with the labelled map.

Both datasets open on **Chameleon** by default. Switch models to compare the same scene, or map an uploaded
drone photo locally in the browser with **LR-ASPP-MobileNetV3**. The viewer includes 200 test photos, English
and Korean controls, CSV export and printable briefings.

### FloodNet Results at a Glance

| Model | Map Accuracy (mIoU) | Cut-Off F1 | False-Safe Rate | Confident-Tier Agreement |
|---|---|---|---|---|
| Chameleon · viewer default | 0.507 | 0.752 | 105/949 (11.1%) | 208/208 (100%) |
| DeepLabV3 ensemble · model switch | **0.617** | 0.817 | 60/888 (6.8%) | 359/361 (99.4%) |
| Chameleon + DeepLabV3 · registered mixture | 0.591 | **0.844** | 46/877 (5.2%) | — |
| LR-ASPP-MobileNetV3 · browser uploads | 0.601 | — | — | — |

The first three metrics cover all 448 test photos. **mIoU** measures mean overlap across five map classes.
**Cut-off F1** balances precision and recall for houses a truck cannot reach. A **false safe** occurs when
the model predicts truck access and the router on human labels does not. The last column measures agreement
for houses predicted reachable under both routing settings on a fixed **100-photo subset**. A dash means
no result is quoted here. [Full results and confidence intervals](#results)

The project adapts [Chameleon](https://github.com/GitGyun/chameleon), a few-shot dense visual generalist,
and benchmarks it against standard fine-tuning in a [pre-registered evaluation study](experiments/phase2/PROTOCOL.md).

---

## Contents

- [How it works](#how-it-works)
- [Results](#results)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Repository layout](#repository-layout)
- [Credits and licences](#credits-and-licences)

## How it works

<p align="center">
  <img src="media/pipeline.svg" width="880" alt="Pipeline: drone photo, flood map (5 classes and a water probability), thresholds tuned on 30 labelled photos, router (truck, boat, on foot), and for every house a status, a confidence tier and minutes.">
</p>

**1. Segmentation.** FloodNet maps clear roads, flooded roads, flooded buildings, dry buildings and water.
RescueNet distinguishes blocked roads and building damage. Other pixels fall outside these five classes.
Both models use the same 50 FloodNet or 20 RescueNet training photos and 30 validation photos per dataset
for threshold tuning.

| Model | How It Works | Where It Runs |
|---|---|---|
| **Chameleon** | Adapts the Chameleon generalist checkpoint; SAM ViT-B refines building outlines on FloodNet | GPU inference, saved predictions on both datasets |
| **DeepLabV3-ResNet50** | Averages three training seeds and four orientations of each image | CPU inference, alternative saved predictions on both datasets |
| **LR-ASPP-MobileNetV3** | Learns from the 50 labelled FloodNet images and 1,395 others with pseudo-labels from DeepLabV3 | ONNX Runtime Web, local browser uploads |

**2. Routing.** A shortest-path search on 4 × 4-pixel cells tracks the mode of travel. A truck can cross
dry roads and, at higher cost, dry yards. A boat can cross water. Once the team starts walking, it stays
on foot. The router accounts for vehicle widths and prevents diagonal shortcuts between touching obstacles.
Each house receives a final mode or “no route”. On saved scenes **human labels supply the houses and automatic
entry point** for both maps. Uploads estimate both from the prediction, so missed houses receive no route.

The [JavaScript tests](app/test/router.test.mjs) compare the [browser router](app/js/router.js) against saved
[Python](src/router.py) results across 400 scene and model pairs. They verify statuses, tiers, costs and
estimated travel times for available routes. The fixtures omit path coordinates.

**3. Confidence.** The normal and cautious routing settings cap estimated wetness for off-road truck travel
at 30% and 5% on FloodNet, and 20% and 15% on RescueNet. The confident tier requires truck access under
both settings. Houses reached only under the normal rule are flagged for review.

**4. Viewer.** Compare the prediction and labelled map with the swipe control. Inspect the water-probability
layer, move the entry point, or use the house list to locate disagreements. The [viewer](app/) supports
keyboard navigation, a colour-blind palette and mobile screens. Printed briefings can span multiple pages.

Links to saved scenes encode the photo, model, house, entry point, map mode, layer and truck risk setting.
They can also specify the colour-blind palette and language. Opacity, marker visibility, zoom and swipe
position are omitted. Local uploads remain in the browser and cannot be shared by link.

## Results

### The Question

How many labels does Chameleon need to outperform a standard segmentation network fine-tuned on the same
training photos? The [Phase 2 protocol](experiments/phase2/PROTOCOL.md) was pre-registered in the repository
before the GPU runs began. It records the training recipe, evaluation splits, decision rules, five amendments
and procedural deviations. The GPU study ran across four dual-T4 sessions (20.5 hours total), with each
Chameleon session verifying prediction parity against saved reference outputs before training.

<p align="center">
  <img src="media/learning-curve.png" width="900" alt="Two panels of mIoU against the number of labelled training photos (log scale). FloodNet: the standard segmenter (orange) starts below Chameleon at 1 photo, meets it around 5 to 10 photos, and is above it from 20 photos on, reaching about 0.64 at all 1,445 photos. RescueNet: the curves overlap from 5 to 20 photos and the standard segmenter keeps rising to 80 photos.">
</p>

*The chart uses 100 test photos per dataset. Training with all 1,445 FloodNet labels scores about 0.64 on
that subset and 0.728 on the full 448-photo test below.*

### What It Found

The table reports single-network DeepLabV3 mIoU minus Chameleon mIoU, paired by photo on the full test
sets unless noted otherwise. Brackets show 95% bootstrap intervals. Negative differences favour Chameleon.
Chameleon also used 30 tuning photos in this comparison.

| Labelled Training Photos | FloodNet (Hurricane Harvey) | RescueNet (Hurricane Michael) |
|---|---|---|
| 1 | **−0.122** [−0.139, −0.106] Chameleon | — |
| 5 | **−0.023** [−0.045, −0.003] Chameleon | −0.008 [−0.025, +0.009] inconclusive |
| 10 | −0.020 [−0.043, +0.004] inconclusive | **−0.023** [−0.040, −0.006] Chameleon |
| 20 | **+0.028** [+0.001, +0.054] DeepLabV3 | Chameleon ahead on 2 of 3 photo draws |
| 50 | **+0.074** [+0.045, +0.107] DeepLabV3 | **+0.060** [+0.014, +0.108] DeepLabV3 (100-photo subset) |

Fourteen FloodNet test photos are [near-duplicates](DATA.md#splits-and-support-sets) of training photos.
Without these 14 photos the 20-photo FloodNet difference becomes inconclusive (+0.022 [−0.001, +0.045]).
The other FloodNet rows keep their conclusions.

- **FloodNet.** Chameleon led with 1 and 5 training photos. The difference was inconclusive at 10.
  DeepLabV3 led at 20 and 50. At 50 it also improved cut-off F1 by 0.060 [+0.015, +0.115] and reduced
  false-safe predictions from 11.1% to 8.1%
  ([routing curve on the 100-photo subset](media/learning-curve-routing.png)).
- **RescueNet.** Chameleon led at 10 training photos and on two of three draws at 20. Under the
  [same total label budget](media/learning-curve-total-labels.png), DeepLabV3 trained on 30 additional
  support photos (excluding the 30 tuning photos) and scored higher at the compared budgets. That comparison
  changes both which images are used and how they are used, so it cannot isolate the effect of tuning.
- **Stability.** Across five FloodNet runs at 50 photos, 100-photo mIoU was 0.487 ± 0.054 for Chameleon
  and 0.555 ± 0.014 for DeepLabV3, both with thresholds tuned on the same 30 photos. DeepLabV3 was ahead
  in all five runs.
- **Validation.** With the same decoding, Chameleon scored 0.519 on the original 30 validation photos and
  0.502 on 100 additional validation photos. The drop passed the pre-specified 0.030 check, though
  overfitting remains possible.
- **Model selection.** The pre-registered rule selected an equal mixture of Chameleon and self-trained
  DeepLabV3. Restricting candidates to CPU models selected the three-seed ensemble. The paired mIoU
  difference (mixture minus ensemble) was −0.026 [−0.053, +0.001], so the evidence did not distinguish their mIoU.

**Which data informed decisions?** Before Phase 2, a [paired test on all 448 FloodNet photos](src/chameleon_refinement_test.py)
governed adoption of the refined Chameleon model. Phase 2 pooled 30 and 100 validation photos to select
FloodNet routing gates and model combinations. A [subsequent comparison](experiments/rescuenet_ensemble.py)
evaluated the RescueNet 100-photo test subset (Chameleon 0.421, ensemble 0.373). The viewer opens both
datasets on Chameleon. See the [data card](DATA.md).

### Final Models, FloodNet Test (448 Photos)

| Model | Labelled Photos | mIoU [95% CI] | Cut-Off Houses F1 | False-Safe Rate | Runs On |
|---|---|---|---|---|---|
| **DeepLabV3 ensemble + flips** (switch) | 50 + 30 | **0.617** [0.583, 0.652] | 0.817 | 0.068 | CPU, about 12× one network |
| Chameleon + DeepLabV3 mix (registered choice) | 50 + 30 | 0.591 [0.556, 0.627] | **0.844** | 0.052 | GPU + CPU |
| LR-ASPP-MobileNetV3, self-trained (browser) | 50 + 30 | 0.601 | — | — | browser, < 1 s |
| DeepLabV3-ResNet50, one network | 50 | 0.581 [0.545, 0.617] | 0.813 | 0.081 | CPU, 0.5 s |
| Chameleon (default) | 50 + 30 | 0.507 [0.474, 0.538] | 0.752 | 0.111 | GPU, 17 s |
| DeepLabV3-ResNet50, all labels | 1,445 | 0.728 | — | — | CPU |
| PSPNet, [FloodNet preprint, Table 4](https://arxiv.org/pdf/2012.02951#page=7) (five-class mean) | 1,445 | 0.848 | — | — | — |

The label counts separate training from tuning. Phase 2 used 100 additional validation photos for model
selection. The [model card](MODEL_CARD.md), [data card](DATA.md) and [protocol](experiments/phase2/PROTOCOL.md)
give per-class scores, variance and deviations. A [label audit](splits/floodnet_label_errors.tsv) found
11 FloodNet test photos with dry lawns or river banks marked as water. Primary scores retain them; the
model card also reports a sensitivity check excluding them.

## Limitations

**Research only. Route estimates have no field verification.**

- On the full FloodNet test the labelled-map router disagreed with about **1 in 9** predicted truck
  accesses for Chameleon and **1 in 15** for the DeepLabV3 ensemble. Even both routing settings can
  agree on an error, as in [house 1 on photo 7595](https://marlenmm.github.io/rescue-router/#s=floodnet_7595&mo=b&h=1).
- Flooded roads had the lowest IoU on the full FloodNet test for both the DeepLabV3 ensemble (0.488) and Chameleon (0.307).
- The two datasets cover hurricanes in Texas and Florida. On two OpenAerialMap examples outside both datasets,
  Chameleon detected flooded streets in India and a lagoon in Jamaica but missed most flat concrete roofs
  and damaged buildings ([`demo/uploads/`](demo/uploads/README.md)).
- Each photo is treated independently. Distances depend on the assumed ground scale, and uploads use FloodNet’s scale.
- Routes are scored against the same router on human pixel labels. This comparison does not measure end-to-end building detection.

## Getting started

**Run the viewer locally** (no install; static assets live in [`app/`](app/)):

```bash
git clone https://github.com/MarlenMM/rescue-router.git && cd rescue-router
python3 -m http.server 8766 --bind 127.0.0.1 --directory app
```

Then open <http://127.0.0.1:8766/#s=rescuenet_12195&h=8&m=gt> (a canal row reached by truck, boat, then on foot).

**Install and test** (Python 3.12 with [uv](https://docs.astral.sh/uv/), Node.js 22):

```bash
uv sync --locked                      # CPU environment from uv.lock (or: pip install -r requirements.txt)
uv run pytest -q                      # tests requiring missing data, caches or weights skip
node --test app/test/*.test.mjs       # 400 scene/model pairs, upload scene builder, Korean UI
```

Build the cache-busted static site locally with `uv run python src/build_viewer.py` (default output `_site/`;
GitHub Pages builds and deploys from `app/` via [`.github/workflows/pages.yml`](.github/workflows/pages.yml)).
To test the built viewer and upload exports in headless Google Chrome, run
`uv run --no-project --python 3.12 --with playwright python app/test/viewer_browser.py`.

**Map drone photos with the trained models** (CPU; weights are attached to the
[v1.0.0 release](https://github.com/MarlenMM/rescue-router/releases/tag/v1.0.0)):

```bash
gh release download v1.0.0 -R MarlenMM/rescue-router -D weights      # or download them from the release page
(cd weights && shasum -a 256 -c SHA256SUMS)
uv run python src/gradio_viewer.py --live_tta --live_decode weights/baseline_deeplabv3_r50_50shot_s0_ens3_tta.json \
  --live_baseline weights/baseline_deeplabv3_r50_50shot_s0.pt,weights/baseline_deeplabv3_r50_50shot_s1_sup0.pt,weights/baseline_deeplabv3_r50_50shot_s2_sup0.pt
```

This serves the viewer on <http://127.0.0.1:7860> with uploads mapped by the tuned FloodNet DeepLabV3
ensemble. It averages three networks and their flipped views, then applies the released thresholds. Gradio
uses a temporary viewer copy and removes it on normal exit.

**Prepare the data.** Download [FloodNet](https://github.com/BinaLab/FloodNet-Supervised_v1.0) and
[RescueNet](https://springernature.figshare.com/collections/RescueNet_A_High_Resolution_UAV_Semantic_Segmentation_Benchmark_Dataset_for_Natural_Disaster_Damage_Assessment/6647354/1),
then set `FLOODNET_RAW` and `RESCUENET_RAW` to the extracted dataset directories. For FloodNet the
script expects `train/train-org-img` and `train/train-label-img`, with the same pattern for `val` and `test`.
For RescueNet it expects `val-org-img` and `val-label-img` alongside the corresponding test folders.
Use new writable folders for output.

```bash
uv run python src/prep_data.py --floodnet_raw "$FLOODNET_RAW" --rescuenet_raw "$RESCUENET_RAW" \
  --work "$PWD/prep-work" --out "$PWD/prepared"
export RR_DATA="$PWD/rr_data"
mkdir -p "$RR_DATA"
for archive in prepared/data/*.tar; do tar -xf "$archive" -C "$RR_DATA"; done
shasum -a 256 -c splits/SHA256SUMS
```

The checksum command verifies all 24 committed [splits](splits/) and [support lists](supports/).
See [DATA.md](DATA.md) for the roles of those files and how the two datasets are mapped.

**Train three DeepLabV3 networks** on the same 50 FloodNet photos (CPU or Apple GPU). The final command
serves an **untuned example** using argmax. For the tuned configuration, use the released weights and
matching `--live_decode` file above.

```bash
for s in 0 1 2; do uv run python src/baseline_seg.py --shot 50 --seed "$s" --support_seed 0; done
uv run python src/gradio_viewer.py --live_tta --live_baseline \
  results/baselines/ckpt/baseline_deeplabv3_r50_50shot_s0.pt,results/baselines/ckpt/baseline_deeplabv3_r50_50shot_s1_sup0.pt,results/baselines/ckpt/baseline_deeplabv3_r50_50shot_s2_sup0.pt
```

### Reproducing the Research

The repository includes the static viewer, test fixtures, split manifests and training/evaluation code.
Raw datasets, training outputs and prediction caches are separate inputs.

| Task | Required Inputs and Command |
|---|---|
| Inspect the rebuild plan | `uv run python src/rebuild_all.py --list` lists stages and dependencies without running them. |
| Rebuild reports and scenes | `uv run python src/rebuild_all.py` uses prepared data plus caches and decodes under `results/kaggle_v2/rr/`. Later comparisons need `results/baselines/` and `results/phase2/rr/`. Flip reports require `results/kaggle_v2/flips/`. See [the script](src/rebuild_all.py) for optional stages. |
| Check saved reports | `uv run python src/rebuild_all.py --check` compares 14 Chameleon results and three DeepLabV3 ensemble results against saved reports, including full-test mIoU, cut-off F1 and false-safe rate. Use `--check --chameleon-only` for the Chameleon checks alone. |
| Train or evaluate Chameleon | Requires a GPU, prepared data, the upstream [Chameleon](https://github.com/GitGyun/chameleon) codebase and its pretrained generalist checkpoint (`generalist.ckpt`). The 2.97 GB checkpoint file used here and two helper modules, `starter_utils` and `downstream.custom`, are not in the upstream repository or its download folder, so these steps do not run from public files alone. See [training](src/finetune.py) and [prediction](src/predict.py). |
| Export the browser model | Place the released LR-ASPP `.pt` in `results/baselines/ckpt/` and its `.json` in `results/baselines/decode/`. With prepared FloodNet test images, run `uv run --locked --with onnx --with onnxruntime python src/export_onnx.py --out browser-export`. The [exporter](src/export_onnx.py) checks ONNX against PyTorch on three photos. |

Four further scripts run on their own. [`chameleon_refinement_decide.py`](src/chameleon_refinement_decide.py)
scores the Chameleon training and prediction variants on the 30 tuning photos.
[`balanced_supports.py`](src/balanced_supports.py) builds a class-balanced list of 50 training photos.
[`run_queue.py`](src/run_queue.py) runs a queue of GPU jobs and skips finished ones.
[`rescuenet_mix.py`](experiments/rescuenet_mix.py) explores mixing Chameleon with DeepLabV3 on RescueNet.

## Repository layout

| Path | Contents |
|---|---|
| [`src/`](src/) | Data preparation, Chameleon fine-tuning and prediction, supervised baselines, decoding, metrics, router, evaluation and bootstrap CIs, reports, viewer build/export and Gradio apps |
| [`src/tests/`](src/tests/) | Python tests (router, metrics and decode, scene packing, study tooling, data-leak guards, resumable training) |
| [`app/`](app/) | Static web viewer: plain HTML/JS, vendored Leaflet and onnxruntime-web, JS router, in-browser scene builder, exported scenes and tests |
| [`experiments/`](experiments/) | Pre-registered Phase 2 protocol and follow-up comparison scripts |
| [`splits/`](splits/), [`supports/`](supports/) | Fixed evaluation splits, labelled-photo support orders and FloodNet label-error audit, SHA-256 verified |
| [`demo/`](demo/) | Example drone photos for live upload demos (disjoint from the viewer's 200 scenes), with sources and licences |
| [`media/`](media/) | README figures and the script that records them from the viewer |
| [`MODEL_CARD.md`](MODEL_CARD.md), [`DATA.md`](DATA.md) | Model capabilities, metrics and limitations; data sources, licences and splits |

## Credits and licences

- Code and documentation: [MIT](LICENSE). Data, models and vendored libraries retain their own licences.
- **Chameleon**: Kim et al., *Chameleon: A Data-Efficient Generalist for Dense Visual Prediction in the Wild*, ECCV 2024
  ([code](https://github.com/GitGyun/chameleon), MIT) with its pretrained generalist checkpoint.
- **SAM** ViT-B: Kirillov et al., *Segment Anything*, ICCV 2023
  ([code](https://github.com/facebookresearch/segment-anything), Apache-2.0).
- **DeepLabV3** and **LR-ASPP-MobileNetV3**: [torchvision](https://github.com/pytorch/vision) (BSD-3-Clause),
  COCO-pretrained weights.
- **FloodNet**: Rahnemoonfar et al. (2021), *IEEE Access*, CDLA-Permissive-1.0. **RescueNet**: Rahnemoonfar et al.,
  *Scientific Data* 2023, CC0 (figshare release). The viewer's photos and labels are derived from them. Two
  [OpenAerialMap](https://openaerialmap.org) crops (CC BY 4.0, CC BY-NC 4.0) are included for live upload demos only.
- Viewer dependencies: [Leaflet](https://leafletjs.com) 1.9.4 (BSD-2-Clause), [onnxruntime-web](https://onnxruntime.ai) 1.30.0 (MIT).

For citation metadata, see [`CITATION.cff`](CITATION.cff) alongside the model and dataset citations above.
