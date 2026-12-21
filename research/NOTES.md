# Notes

The research record of this repo, by topic: what holds, what was tried and dropped (key number, reason), what is open. Usage is in the [README](../README.md). Scripts behind a shipped decision sit next to this file (`box_fix/`, `window/`, `rope/`, `mask_fix/`, `prune/`, `profile/`, `prompt_free/`, `objectness/`, `saco/`); reusable tools are in `tools/`; dropped scripts are in git (`git show 216c018:<path>`).

Setup unless noted: RTX 3050 Ti 4 GB laptop, WSL2, TensorRT 11.5, FP16. Timings repeat to about ±10% (the laptop throttles above ~75 C). Accuracy sets: COCO val2017, 300 images with person/car/dog/cup (`box_fix/residual.py`) unless noted.

## Decisions in force

| Topic | Decision | Why (section) |
|---|---|---|
| Reference | fixes are judged against the stock 1008 model's own detections; COCO labels only describe the 1008 model (AP 0.706, AP50 0.903) | SAM3 is a general model, the goal is its 1008 behaviour at a smaller size (2) |
| imgsz | default 672; recommended 336 / 672 / 1008 | whole 24-patch windows: the ViT runs as trained (1) |
| ViT | windowed layers positions 0..w-1; global layers `interp` (step 24/H) | the damage is the number of layers with a wrong step; `interp` is stock at 1008 (1) |
| Boxes | grid + size patch in the decoder | removes the -14% width bias (2) |
| Classes | one slot per class, N classes = N DETR passes | nothing training-free puts N classes in one slot (4) |
| Prompt-free | official: empty `classes` = learned 8-token prompt `prompts/object.pt` | only training gives usable scores (5) |
| Precision | FP16, strongly typed, `pixel_values` fp32 | (7) |

## 1. Input size and the ViT (`window/`, `rope/`)

SAM3's ViT (patch 14) has 28 windowed layers (24 x 24 windows) and 4 global ones (7, 15, 23, 31), 2D RoPE (16 frequencies per axis). It was trained at 1008 (grid 72 = 3 x 3 windows).

**Patch count decides, not patch size**: at grid 50, 700 px / patch 14 and 1000 px / patch 20 give AP50 0.837 / 0.834; at 420, patch 10 (grid 42) 0.788 vs patch 14 (grid 30) 0.655, the same as resizing to 588. Patch stays 14.

**Window** (`VIT_WINDOW = "auto"`): n = max(1, H // 24) windows per side, each max(24, ceil(H / n)) wide. On 336 / 672 / 1008 this is exactly the trained 24-window, so the recommended sizes run the ViT as trained. Other sizes stretch the window over the grid instead of zero-padding it to a multiple of 24 (stock), and TensorRT time follows the real grid instead of the padded one:

| imgsz | windows | stock (padded) | stretched |
|---|---|---|---|
| 420 | 1 x 1, w 30 | 88.0 ms | 63.6 ms |
| 448 | 1 x 1, w 32 | 90.2 | 67.3 |
| 700 | 2 x 2, w 25 | 203.5 | ~150 |

(TensorRT, person, b1; 5 classes at 420: 133-139 -> 98-102 ms.) Windows under 20 patches lose accuracy (16-18: -0.02 AP50), 20 and up are within noise; below 336 one padded 24-window. Masked pad keys and sliding windows: within noise, dropped.

**RoPE.** Windowed layers are trained with positions 0..23 (step 1); global layers with the 72 positions squeezed into 0..23.67 (step 1/3; `interp` = 24/H at any size, the same image point keeps its position). What a wrong step does (`rope/survey.py`, `box_fix/residual.py --vit`, stock 1008 against itself):

| change | layers | IoU | lost | invented | AP |
|---|---|---|---|---|---|
| global step 1 (x3) | 4 | 0.959 | 7.6% | 84 | 0.703 |
| global step 1/4 | 4 | 0.979 | 4.0% | 39 | 0.707 |
| global positions all 0 | 4 | 0.939 | 13.1% | 79 | 0.691 |
| windowed x2.4, layers 6, 14, 22, 30 | 4 | 0.963 | 5.4% | 61 | 0.707 |
| windowed x1.5 | 28 | 0.950 | 6.1% | 101 | 0.709 |
| windowed x0.5 | 28 | 0.901 | 33.1% | 57 | 0.629 |
| windowed x2.4 | 28 | 0.887 | 52.5% | 66 | 0.501 |
| windowed off | 28 | 0.773 | 97.1% | 46 | 0.047 |

- **The damage is the number of layers with a wrong step, not the layer type.** Both kinds spread Q/K energy alike over the bands (high / mid / low: windowed 0.34 / 0.27 / 0.39, global 0.39 / 0.26 / 0.35); per layer a global one is even more step-sensitive (attention change 0.41 at x3 vs 0.27 at x2.4), but 4 wrong layers are absorbed and 28 compound.
- The error grows with the distance from the trained step, so `interp` is never worse; at 672 every global step is within 0.01 AP (interp 0.487, 1/3 0.477, 1 0.478, 1/4 0.478; off 0.449).
- A windowed layer's own `precompute_positions(w)` squeezes any window into 0..24: AP 0.655 -> 0.283 at w10 (positions 0..9: 0.603). Positions beyond the trained range in global layers are harmless.

**Accuracy per size** (`fix = true` against stock 1008; IoU by 1008 box width 0-32 / 32-64 / 64-128 / 128-256 / 256+ px):

| imgsz | fix | IoU | lost | invented | w bias | h bias | IoU by size | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| 336 | stock | 0.743 | 72.5% | 534 | -14.9% | -7.8% | .60 .55 .63 .72 .83 | 0.228 | 0.392 |
| 336 | fix | 0.795 | 61.3% | 301 | -4.4% | -1.4% | .60 .65 .74 .83 .89 | 0.361 | 0.565 |
| 672 | stock | 0.795 | 27.5% | 196 | -12.1% | -6.9% | .63 .71 .83 .90 .94 | 0.487 | 0.790 |
| 672 | fix | 0.871 | 23.2% | 97 | -3.3% | -1.6% | .75 .84 .91 .94 .97 | 0.626 | 0.880 |
| 1008 | fix | 1.000 | 0 | 0 | 0 | 0 | identical to stock | 0.706 | 0.903 |

The lost objects are small: at 672 (fix) 48% of those under 32 px and 26% of 32-64 px at 1008, under 6% from 64 px; at 336 96% and 81%. 672 gives AP50 0.880 against 0.903 at 1008 (APs 0.347 vs 0.516) for ~2.3x less ViT time. At 1008 `fix = true` gives the stock detections exactly (every patch is the identity at 72).

Checks: the default forward is bit-identical to the eager research configs at 280, 420, 588, 700 (`window/engines/check_export5.log`); `fix = false` is bit-identical to the pre-2026-12 export.

## 2. Boxes at imgsz != 1008 (`box_fix/`)

At grid H != 72 the stock decoder puts boxes toward the top-left and too small (width -14% at 336-504, -11% at 700, +8% at 1260). `fix.py` patches the decoder at import, both the identity at H = 72:
1. **Grid**: `Sam3DetrDecoder._get_coords` returns `arange(H)/(H-1) * 71/72` (stock stretches the end to 1).
2. **Size**: the w, h of the reference-box sine embedding in cells / 72 (`w x H/72`, `fix.BOX_SIZE_FIX`). Grounded, not fitted: mis-stating the size by 72/H at 1008 reproduces the shrink of grid H.

Each fix alone at 420 (window on, against stock 1008):

| | grid | size | IoU | lost | invented | w bias | h bias | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| stock SAM3 | | | 0.764 | 63.5% | 494 | -14.1% | -7.7% | 0.275 | 0.498 |
| window only | | | 0.761 | 61.9% | 473 | -14.3% | -7.6% | 0.279 | 0.475 |
| window + grid | x | | 0.786 | 60.9% | 461 | -13.8% | -6.9% | 0.317 | 0.525 |
| window + size | | x | 0.773 | 53.2% | 288 | -3.2% | -2.4% | 0.359 | 0.647 |
| window + grid + size (`fix = true`) | x | x | 0.811 | 50.2% | 245 | -4.0% | -2.1% | 0.444 | 0.676 |

The ViT window alone barely changes anything (IoU 0.764 -> 0.761, AP +0.004): it is a speed fix. The size patch carries the bias (-14 -> -3%) and the invented boxes (473 -> 288), +0.080 AP alone; the grid patch moves IoU more (it removes the top-left shift), +0.038 alone and +0.085 on top of size (together +0.165, more than the sum).

**What is left**: a bias on small objects only (420, 1008 width 0-32 / 32-64 / 64-128 px: -20 / -10 / -5%; 700: -7 / -3.5 / -2%) and lost small objects. Not the pixels or the ViT (a 420 image pasted into a grey 1008 canvas has no bias): the DETR encoder and decoder attend over 900 tokens instead of 5184, so no grid constant removes it.

| Tried | Result |
|---|---|
| `pad72`: DETR over the trained 72 x 72 field, small-grid features in a corner, grey-1008 features around | bias gone (width +0.2%), IoU 0.810 -> 0.886, lost 51 -> 37% at 420; head 1.5-3x slower (eager 1 row 61 -> 92 ms, 4 rows 74 -> 226); not shipped, worth it if small objects at low imgsz matter |
| RPB deltas in cells / 72 | overshoots +10% at every size |
| query centre / keys / whole decoder / DETR encoder in the 72 frame | no change, or loses objects (decoder: lost 70%) |
| constant w/h bias on the box head | right at 420, +4.7% at 700, +7.9% at 1008 |

SAM3.1 (multiplex checkpoint) shows the same shrink; not supported. `box_fix/compare_bus.py` draws bus.jpg against the 1008 model.

**Check on SA-Co/Gold** (SAM3's own benchmark, SA-1B subset: 997 images, 13258 image-phrase pairs of which 5590 have no object, mostly 2-4-word phrases; boxes only; `saco/run.py`, `saco/score.py`, eager FP16). Against the GT of annotator a (score >= 0.5, IoU 0.5; cgF1 = 100 x positive micro F1 x pair-level MCC; human = annotator b):

| | F1 | MCC | cgF1 | AP50 | false positive on empty pairs | cgF1 1 / 2 / 3 / 4+ words |
|---|---|---|---|---|---|---|
| stock 1008 | 0.679 | 0.772 | 52.4 | 0.843 | 16.7% | 58.9 / 54.3 / 49.9 / 46.7 |
| 672 `fix = true` | 0.630 | 0.766 | 48.3 | 0.811 | 16.8% | 51.9 / 50.5 / 45.1 / 45.5 |
| 672 stock | 0.572 | 0.767 | 43.8 | 0.773 | 16.8% | 46.8 / 45.5 / 41.1 / 43.1 |
| 336 `fix = true` | 0.406 | 0.703 | 28.5 | 0.644 | 14.1% | 28.9 / 28.1 / 26.9 / 35.2 |
| human (b vs a) | 0.694 | 0.851 | 59.1 | | 8.7% | 64.4 / 61.5 / 55.1 / 53.3 |

Against the 1008 detections (32085 objects >= 0.5): 672 fix IoU 0.871, lost 24.0% (77% of them still there under 0.5), invented 11.8%, w / h bias -3.3 / -2.1%; 672 stock IoU 0.803, lost 29.1%, invented 19.0%, w / h -10.5 / -7.4%, centre -3.7 / -3.2%; 336 fix IoU 0.804, lost 63.6%. Same picture as COCO: the fix removes the bias and the centre shift (+4.4 cgF1 at 672, all from localisation: MCC unchanged), what is left is small objects (672, 1008 width 0-32 px: lost 50%, w -8.7%). Longer phrases cost the 1008 model and people alike; presence (MCC, empty-pair false positives) does not depend on imgsz. Eager timings: ViT 512 / 218 / 74 ms per image at 1008 / 672 / 336, head 41 / 18 / 8 ms per pair. The other 6 subsets need the MetaCLIP images (Roboflow).

## 3. Masks (`mask_fix/`)

Both fixes shipped; 420 `person` on COCO: mask IoU vs GT 0.545 -> 0.675, area vs GT 0.65 -> 0.87, boxes and scores unchanged.

| Finding | Number |
|---|---|
| no shift in the model: mask centroid vs box, GT and the 1008 mask | within 0.004 of the box (≤ 0.5 px at 420); engine vs eager IoU 0.996 |
| the parser samples the mask bilinearly over the exact box at ceil(cells x 2) (deepstream-ovd); whole cells floor(x1)..ceil(x2) stretched over the box shrink it | area ~0.9 of GT, against 0.64-0.75 |
| the mask head runs the prompt cross-attention, so the wrapper equals transformers' `Sam3Model` (`mask_fix/hf_check.py`) | mask IoU 0.999-1.000 (without it 0.943-0.980), cost < 1% |
| 36 x 36 output vs full-resolution logits | -0.07-0.09 mask IoU, most at 1008 and small objects; a larger mask changes the contract |

Open: masks against the 1008 masks.

## 4. Classes: cost and ways to change them at runtime

Only the DETR encoder, decoder and mask head run per class slot; the ViT runs once. TensorRT 420 b1: 1 -> 4 classes +18 ms (~6 ms per class: encoder 3.1 -> 7.0, decoder 11.7 -> 14.1, mask head 1.7 -> 5.0). Batching the slots (rows) is what keeps it at ~6 ms: the head is launch-bound, the weights are read once per layer for all rows.

| Way | Status | Key numbers |
|---|---|---|
| `baked`: classes as constants, slots in the batch axis | shipped (`ovd/1`) | one engine per class set; re-export to change |
| `text` split (`ovd/2`): `vit.engine` once per image, `head.engine` per (image, class) row, `text_encoder.engine` | shipped | head 5.7 ms per row + 4 (R = 1 / 4 / 8: 10.0 / 23.4 / 46.0 ms); context ~48 MiB per `max_rows` row (8: 390 MiB); deepstream-ovd 2 cameras 45 fps with masks vs ~29 for the old one-engine text; class change 0.2 s known / 6.6 s new, no stall |
| external text (`classes = external:K`, plugin `OvdExternalText`, `ovd_set_text`) | prototype | a `baked` engine with live classes in stock `nvinfer`: bit-identical to baked on the same features, same speed (b1 78.1 vs 77.8 ms, b2 141.7 vs 142.1); deepstream-ovd 13.6 vs 13.8 fps, switch ~0.5 s known / ~8 s new; empty slots still cost ~6 ms each |
| one-engine `text` with 5 fixed slots | dropped | ~100 ms at b1 whatever the use; a class change reloaded the 968 MB engine (11-15 s stall) |
| data-dependent rows: compact slots (`nonzero`/`index_select`), `external:K:dynamic` (slice to k) | dropped | compact: faster only at 1-2 slots, 8-13% slower than baked at 1 (host sync, no CUDA graph, DETR out of Myelin fusion); dynamic k does not build on TensorRT 11.5 ("Could not find any implementation for node {ForeignNode[...Sigmoid]}") |
| fewer queries (200 per slot) | dropped | 100 / 50 / 25 keep ~83-90 / 68-82 / ~59% of detections, time unchanged |

**N classes in one slot, no training** (500 val images, 420, mean AP over the classes; scripts in git at `203532a`, `2d0565f`, `0ee7f50`):

| Variant | N = 2 | N = 4 | N = 8 |
|---|---|---|---|
| one slot per class (reference) | 0.31 | 0.41 | 0.45 |
| all names in one slot (concatenated, one sentence, BOS/EOS segments, block-wise attention) | 0.19 | 0.11 | 0.05 |
| fused text (token mean / sum / max, any calibration) | 0.18 | 0.14 | 0.02 |
| fused DETR encoder, decoder per class | 0.18 | 0.13 | 0.02 |
| hand groups, 4 slots | | | 0.23 |
| one prompt-free slot, queries classified by the names (80 classes) | | | 0.008 (80 slots: 0.384) |

One class survives, the rest go to ~0. **The class is lost in the DETR encoder**: a decoder per class gives the same as its last layer per class, and no scoring trick helps. The decoder queries carry "an object here", not which (right class top-1 9.7%, top-5 28%; chance 1.25 / 6.25%); no CLIP-aligned vision head exists; nothing reads a token wider than 256. The saving would be small anyway (eager N = 8: 75 vs 58 ms). Worth trying only with training: trained group prompts, or a projection on cached queries (200 x 256 -> classes).

## 5. Class-agnostic detection: prompt-free and objectness (`prompt_free/`, `objectness/`)

**Prompt-free (shipped)**: one class slot holds 8 trained text tokens (`prompts/object.pt`, trained as `all_t8`), the model frozen; speed of a one-class engine (78.6 vs 78.9 ms b1), no host post-process. Score threshold ~0.1-0.2.

| 500 val images never trained on, 420 | box R@0.5 | mask R@0.5 | AP@0.5 |
|---|---|---|---|
| prompt-free (`all_t8`) | 0.751 | 0.619 | 0.475 |
| the 80 true names (16 passes of 5) | 0.745 | 0.618 | 0.582 |
| trained on the 20 VOC classes only, non-VOC objects | 0.668 | | |
| word `object` / `thing` | 0.49 / 0.56 (AR) | | 0.04 / 0.07 |
| best training-free construction (92 tried: name means, concatenations, groups) | 0.66-0.71 | | 0.04-0.10 |

- Training (`prompt_free/learn_prompt.py`): ViT + FPN features of 6000 train2017 images cached at 420, only the 8 x 256 prompt optimised through the frozen FP16 DETR (Hungarian, focal + L1 + GIoU + presence BCE), AdamW 3e-3, batch 8, 3 epochs, 9 min. Traps: detach the last reference box and do the inverse sigmoid in fp32; train padded to 32 tokens.
- Weak spot: scores (recall at score ≥ 0.3: 0.55 vs 0.67 for the names). The nearest word to the prompt is `object` (cosine 0.92) and scores 0.483: no word lives there.
- Dropped: 4 slots trained jointly (0.681 vs 0.731, +18 ms); 3 or 32 tokens; more epochs; accessory-free training; post-processes (containment -0.15 recall, min area -0.095); a point grid through the tracker (15 x 15 points, mask R 0.62 raw / 0.48 after the host post-process no pipeline runs, 122 ms vs 79).
- Not tried: aux losses on earlier decoder layers, more data (LVIS, Objects365), a score calibration term.

**Other class-agnostic detectors** (OWLv2 objectness, Grounding DINO, OmDet-Turbo, D-FINE on the seen/unseen COCO protocol; exporter, scripts and results): moved to ModelTemplate `Objectness/`. OWLv2 960 image-only finds more unseen objects (AR@100 0.627 vs 0.447) at 47 vs 79 ms, without masks.

## 6. Speed: where the time goes and pruning (`profile/`, `prune/`)

TensorRT, 420 b1 (`--dumpProfile` scaled to the unprofiled median):

| block | 1 class | 4 classes | b4, 1 class |
|---|---|---|---|
| ViT, 28 windowed layers | 37.1 ms (61%) | 42.7 (54%) | 144.9 (68%) |
| ViT, 4 global layers | 5.4 (9%) | 6.0 (8%) | 20.8 (10%) |
| FPN neck | 1.2 | 1.3 | 4.8 |
| DETR encoder | 3.1 | 7.0 | 6.9 |
| DETR decoder + heads | 11.7 (19%) | 14.1 (18%) | 28.1 |
| mask head | 1.7 | 5.0 | 5.7 |
| total | 61.0 | 79.3 | 213.9 |

- The decoder is launch-bound (~485 Myelin kernels, 12-14 ms for few FLOPs). No gain: heads on the last decoder layer only (TensorRT already drops unused layers), CUDA graphs (78.5 vs 78.9 ms). Detections-only would save ~1.7 / ~5 ms (1 / 4 classes), not built.
- **Pruning** (`prune.py <config> --images DIR`): a ViT sub-block replaced by zero costs ~1.3% of the time each; ranked on your images against the unpruned model (no labels), it stops at the first block that loses or invents an object or drops the mean score by > 0.02. Result: ~6 sub-blocks, 6-8% faster, ≤ 0.01 AP50.
  - A fixed 16-block list (-20% time) cost person -0.03, car -0.06, chair -0.07, **dog -0.25 with 20 invented boxes**: which blocks can go depends on the classes; rank on 20+ images with the deployment's class mix.
  - At 700 pruning costs less (16 blocks: -0.009 vs -0.030 AP50 at 420). DETR blocks: no (cumulate, 18 of them save 1.2 ms of 84).
- Worth trying: the ViT is the bill: a smaller imgsz, pruning, a distilled or INT8 ViT (INT8 is outside the FP16 rule: the user decides).

## 7. Export and precision

- FP16 strongly typed: the ONNX dtype is the engine precision (`onnx_to_fp16`, no shape inference: it needs ~7 GB RAM). An engine loads only in the TensorRT version that built it; the ONNX travels.
- **`pixel_values` stays fp32**: `nvinfer` only writes float32 images; an fp16 input ran with no error and no detections. Run an I/O type change through its real consumer.
- BF16 dropped: `ConvTranspose` has no BF16 kernel, the build that worked gave NaN, and it was 26% slower. FP32 only as a rare reference; never `torch.autocast` over FP32 weights (8 s vs 0.2 s per forward on 4 GB).
- `weight/timing.cache` cuts a ViT build from 110 to 42 s; `HF_HUB_OFFLINE=1` cuts model load from 20-36 min to 15 s.

## 8. Not measured

`text` accuracy beyond person with the current defaults; 1008 as a TensorRT engine for the profile; non-square inputs (camera aspect ratios); 960 / patch 20 against 672 / patch 14 box tightness; `pad72` on TensorRT; masks against the 1008 masks; compound prompts one by one (`person using phone` against `person`; by phrase length see section 2).
