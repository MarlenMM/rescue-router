# Example Uploads and Reference Chameleon Results

FloodNet test photos (CDLA-Permissive-1.0, 1024×768) that are **not** in eval100 (so the web viewer does not
show them) and are **not** near-duplicates of the 50 support photos (`results/kaggle_v2/report/dupes/`). None
was used in training. Reference counts below come from the Chameleon full-test routing evaluation
(`results/routing/full/`, FloodNet 50-shot, tuned decode, router v3). The `results/` reports are not included
in this repository.

| File | Scene | Labelled Map (Truck / Boat / Foot / None) | Prediction | Houses Agreeing |
|---|---|---|---|---|
| `floodnet_7307.jpg` | **Flooded street (primary demo)** | 6 / 5 / 2 / 0 | 7 / 4 / 2 / 0 | 11 of 13 |
| `floodnet_6844.jpg` | Dry cul-de-sac, all by truck | 10 / 0 / 0 / 0 | 10 / 0 / 0 / 0 | 10 of 10 |
| `floodnet_11483.jpg` | Higher, wider shot: river and a row of houses | 18 / 1 / 1 / 0 | 18 / 1 / 1 / 0 | 20 of 20 |

An upload has no ground-truth labels, so the viewer derives buildings and the automatic entry point from the
prediction itself; counts can therefore differ slightly from the labelled-building table above.

## Out-of-Distribution Drone Photos (OpenAerialMap)

Nadir drone orthophotos from [OpenAerialMap](https://openaerialmap.org), cropped to roughly 73 × 55 m
(1024 × 768 at ~7 cm/px, matching FloodNet's footprint) from zoom-21 tiles. Training and tuning excluded these
locations and events. Because they have no pixel labels, only live inference (in-browser ONNX or Gradio) maps
them. Observed qualitative behaviour under Chameleon: in **Vijayawada**, flooded streets are segmented well
but flat concrete roofs are almost entirely missed (2 houses detected); in **Jamaica**, the lagoon and intact
hip-roof house are detected, while the dry dirt road and part of a white roof are predicted as water and
damaged structures are missed—an expected domain gap for models adapted on suburban Texas imagery.

| File | Location and Event | Source (OpenAerialMap Entry, Provider, Licence) | Crop Centre |
|---|---|---|---|
| `external_vijayawada_india_flood.jpg` | Vijayawada, India: city streets under brown floodwater beside a dry railway embankment | "VJWD_FLOODS", Bhuvan (ISRO), CC BY 4.0 | 16.532681, 80.632265 |
| `external_jamaica_hurricane_melissa.jpg` | South-west Jamaica, after Hurricane Melissa (flown 15 Nov 2025): floodwater, damaged houses, dry dirt road | "JAM_HMel_MAN_BN40-PART", HOT-PH, CC BY-NC 4.0 | 18.165528, -77.912150 |

## Ten FloodNet Validation Photos

The [`floodnet_val/`](floodnet_val/) directory contains ten FloodNet validation photos (768×576) with flooded
streets and flooded houses. All ten entered [`confirm100`](../../splits/floodnet_val_confirm100.txt) and were
used for validation and model selection, so they are unsuitable as independent test examples. Labels are
included; see [`floodnet_val/README.md`](floodnet_val/README.md) for frame-proximity caveats.
