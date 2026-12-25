# Ten FloodNet Validation Photos

All ten photos entered [`confirm100`](../../../splits/floodnet_val_confirm100.txt), which was pooled with
`val30` for Phase 2 routing-gate and model selection. They are validation examples and unsuitable for
independent testing.

Taken from the FloodNet **val** split at 768×576 (model input resolution). None appears in the 50-photo
support set, balanced or pseudo-label pools, `val_tune30`, or the 448-photo test split, and none sits within
3 frame numbers of a training photo. Every photo contains flooded streets and flooded houses (labels in
`labels/`, FloodNet raw classes: 1 building flooded, 2 building dry, 3 road flooded, 4 road dry, 5 water).

Caveat: FloodNet comprises sequential video frames, and the flooded segment of the flight (frames ~7260–7610)
spans all splits, so most of these photos sit 1–2 frames from a **test** photo (similar scenes rather than new
locations).

| Photo | Flooded Road | Flooded Houses | Dry Houses | Water | Note |
|---|---|---|---|---|---|
| 7309 | 21% | 4 | 11 | — | Mixed dry / flooded street |
| 7337 | 62% | 8 | 3 | — | Wide flooded road, power line |
| 7369 | 5% | 5 | 0 | 74% | Large flooded field, tennis court |
| 7407 | 13% | 12 | 1 | — | Flooded backyards |
| 7417 | 17% | 22 | 0 | 2% | Dense block, flooded street |
| 7516 | 10% | 15 | 1 | — | Distance to nearest training frames (7 / 25) |
| 7519 | 14% | 16 | 0 | — | Block next to a dry path |
| 7576 | 17% | 20 | 0 | — | Flooded cul-de-sac |
| 7592 | 20% | 3 | 12 | — | Crossroads, dry houses on flooded streets |
| 7599 | 25% | 18 | 0 | — | Deep street flooding |
