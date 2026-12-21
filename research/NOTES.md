# Notes

The one research record of this repo: per direction what is worth trying, what was tried and dropped (key number and reason), the conclusion. Usage is in the [README](../README.md). Scripts that back a shipped decision sit next to this file (`box_fix/`, `window/`, `prune/`, `mask_fix/`, `profile/`, `rope/`, `prompt_free/`, `objectness/`), reusable tools in `tools/`. Scripts of dropped directions were deleted: `git show 216c018:<path>`. Raw per-run results are CSVs in their folder (older JSON/logs: `git show 4ee50ab:<path>`). Old names: `set-classes` = `baked`, `open-text` = `text`.

Dev machine unless noted: RTX 3050 Ti 4 GB laptop, WSL2, TensorRT 11.5, Python 3.14. The laptop throttles above ~75 C: let it cool before timing; numbers repeat to about ±10%.

## Decisions in force

- **Fixes are judged against the stock 1008 model's own output**, not COCO labels (SAM3 is a general model; the goal is the 1008 behaviour at a smaller size). COCO GT only describes the 1008 model: AP 0.706, AP50 0.903, recall 0.854 at score 0.5.
- **Default imgsz 672; recommended 336 / 672 / 1008** (whole numbers of the ViT's trained 24-patch windows, section 6).
- **ViT RoPE**: windowed layers always step 1 (positions 0..w-1); the 4 global layers use `interp` (step 24/H, identical to stock at 1008). Reason: the damage of a wrong step depends on how many layers get it (4 vs 28), not on the layer type; `interp` is never worse and equals stock at 1008.
- **N classes cost N DETR passes**; one slot for N classes fails without training (section 2). Prompt-free (a learned 8-token prompt) is official: empty classes = prompt-free (section 3).
- FP16 only; FP32 only as a rare reference, never `torch.autocast` over FP32 weights (spills out of 4 GB: 8 s/forward vs 0.2 s).

## 1. Precision and TensorRT typing

**Verdict: FP16, strongly typed; BF16 dropped.**
- BF16 (probe `git show 216c018:research/bf16_probe.py`): `ConvTranspose` has no BF16 kernel; the build that worked gave NaN on every output (not root-caused) and was 26% slower (b1 106 vs 84 ms, b4 394 vs 318). FP16 does not overflow on this model. Worth a look only for a model that does.
- TensorRT 11 is strongly typed: the ONNX dtype is the engine precision, so `export.py` converts the FP32 graph with `onnx_to_fp16` (no shape inference: it needs ~7 GB RAM). TensorRT 10 needs `--stronglyTyped` (`run_trtexec` always passes it). An `.engine` loads only in the TensorRT version that built it; the ONNX travels.
- **`pixel_values` must stay fp32**: `nvinfer` only writes float32 images; with an fp16 input the pipeline ran with no error and no detections (the engine alone was fine; the `nvinfer` log showed `INPUT kHALF`). Lesson: run an I/O type change through its real consumer.
- `run_trtexec` uses `weight/timing.cache` (ViT build 110 -> 42 s; delete after a TensorRT/driver change). `HF_HUB_OFFLINE=1` cuts model load from 20-36 min to 15 s. 7 GB RAM: the export can be OOM-killed while `trtexec` runs (the child keeps going).

## 2. Queries, class slots, compact slots

**Verdict: no `num_queries`, no compact slots, one slot per class.** Cost is linear in classes and nothing training-free avoids it.
- **Fewer queries** (200 per slot): truncating to 100/50/25 kept ~83-90 / 68-82 / ~59% of detections and the forward time did not move (ViT + DETR encoder dominate). Only 85 of 200 fired on the test clip but which ones depends on the image (no fixed best N). Queries are conditioned on one prompt, so no pool shared across classes.
- **Class cost** (TensorRT, 420 b1): 1 -> 4 classes +18 ms (~6 ms per class: encoder 3.1 -> 7.0, decoder 11.7 -> 14.1, mask head 1.7 -> 5.0). Only encoder, decoder and mask head run per slot; the ViT runs once.
- **Compact text slots** (DETR on used rows only via `nonzero`/`index_select`; code in `6c3dcd6`, `41eb833`): faster only with 1-2 slots (b1 89 vs 98 ms), slower with 5 (121 vs 99, b4 397 vs 326), and 8-13% slower than `baked` at 1. Data-dependent shapes sync the host, break CUDA-graph capture and take the DETR out of Myelin fusion. AP unchanged (0.664 vs 0.666). The split (section 10) covers the need.
- **One slot, N classes, no training** (scripts removed, in git at `203532a`, `2d0565f`, `0ee7f50`; 500 val images, 420, mean AP over classes):
  - Classify the decoder queries of one prompt-free slot by the class names: mAP 0.008 against 0.384 for 80 slots. The queries carry "an object here", not "which": of 2691 coverable GT boxes the right class is argmax for 9.7%, top-5 for 28% (chance 1.25 / 6.25%). Class information enters through the prompt cross-attention.
  - All N names in one slot (concatenated, one sentence, BOS/EOS segments, block-wise cross-attention): N = 2 / 4 / 8 gives mAP 0.19 / 0.11 / 0.05 against 0.31 / 0.41 / 0.45 for N slots; one class survives, the rest go to ~0. At 80 names 0.008.
  - Fused text without training (token mean/sum/max, pooled token, any calibration): 0.18 / 0.14 / 0.02; hand groups of 4 slots for 8 classes 0.23 (best, under half). Per-class decoder or only the last decoder layers after a fused encoder: 0.177 / 0.130 / 0.018, same for 1 or 6 layers: **the class is lost in the DETR encoder**, no decoder- or scoring-side trick brings it back. A per-token feature concatenation cannot work: hidden size is 256, nothing reads a wider token. No CLIP-aligned vision head exists in the checkpoint.
  - Time: eager decode is launch-bound (N = 8: 75 vs 58 ms for one slot), so the saving would be small anyway.
- **Worth trying (training needed)**: group slots with trained prompts per group, a small trained projection on cached queries (200x256 -> 80), or training the prompt and class heads together; the last is the only one that can reach N slots.

## 3. Prompt-free

**Verdict: official, `baked` with an empty class list.** One class slot holds `all_t8`: 8 trained text tokens (`classes = object@output/prompt_free_learned/all_t8.pt`), the whole model frozen. It runs at the speed of a one-class engine (78.6 vs 78.9 ms b1) and needs no host post-process. Use score ~0.1-0.2 (about 0.3 for few boxes).
- **Result** (500 COCO val2017 images never trained on, 420, class-less NMS 0.7, top 100): box R@0.5 0.751, mask 0.619, AP@0.5 0.475; the 80 true names (16 passes of 5) give 0.745 / 0.618 / 0.582. TensorRT engine equals eager. Trained on the 20 VOC classes only (`voc_t8`) it keeps non-VOC at 0.668 (word `object` 0.634, true names 0.732): it generalises, best on what it saw. Weak spot: scores (recall at score >= 0.3: 0.55 vs 0.67 for the names, 7.9 vs 14.8 boxes/img); small objects (<1% of the frame) 0.584 vs 0.573 for the names, as at every 420 setting.
- **Method** (`prompt_free/learn_prompt.py`): ViT + FPN features of 6000 train2017 images cached at 420; only the 8x256 prompt is optimised through the frozen FP16 DETR with a DETR loss (Hungarian, focal + L1 + GIoU + presence BCE), AdamW 3e-3, batch 8, 3 epochs, 9 min. Traps: detach the last layer's reference box and do the inverse sigmoid in fp32 (fp16 backward goes NaN); train the prompt padded to 32 tokens like a real one (padded and unpadded differ).
- **Words fail**: `object` AR 0.49, AP 0.04; `thing` 0.56 / 0.07; nearest word to `all_t8` among 32k candidates is `object` (cosine 0.92) and scores 0.483 against 0.752: no word lives where training moves it.
- **Training-free constructions** (92 tried: mean of names, token concatenation, arithmetic, groups): best 0.66-0.71 recall (pooled one-token mean of the 20 VOC names 0.710), but AP 0.04-0.10 and no detection above score 0.3. Only training gives the scores.
- **Dropped variants**: 4 slots trained jointly (0.681 vs 0.731 recall, +18 ms); 3 / 32 tokens (8 is best on AP; 32 learns slower); more epochs (non-VOC 0.654 -> 0.638); accessory-free training (`noacc_t8`: no better; `nohand_t8`: AP 0.490, 7.0 boxes/img at 0.3, accessory recall 0.561 vs 0.594: not worth a retrain); post-processes: containment suppression -0.15 recall, min area 0.003 -0.095 recall (removes real small objects, medium/large untouched), the part-like share does not move.
- **Not tried**: aux losses on earlier decoder layers, more/other data (LVIS, Objects365), a score calibration term, imgsz 588 for small objects.
- **Point grid through the tracker** (parked, `prompt_free/export_prompt_free.py`, `infer_prompt_free.py`, `eval_prompt_free.py`): 15x15 points, 3 masks per point at 120x120, 122 ms at 420, mask recall 0.62 raw / 0.48 after a host post-process (NMS by mask IoU, containment, min area) that no pipeline runs; imgsz 700 with 256 points 0.74 raw. Dropped for the learned prompt (mask 0.637 at 79 ms). The predicted IoU ranks parts above objects, so no score filter. Generic words for the detector: recall 0.21-0.42.

## 4. Class-agnostic objectness, boxes only (`objectness/`)

**Verdict: OWLv2 is the better base for "every object, boxes only"; SAM3's learned prompt for masks and scores.** Target: a `baked` engine with one class `object` under `ovd/1`. Not integrated.
- **OWLv2 B/16 (ensemble), image-only path (ViT + box head + objectness head, no text), native 960**, Apache-2.0: unseen (60 non-VOC COCO classes, 500 val images) R@0.5 0.872, AR@100 0.627, as good as a COCO-supervised D-FINE-S (0.625); a plain ViT graph (`export_owlv2.py`, manifest `ovd/1`, stretch input): TensorRT FP16 **47 ms b1** (eager 82), 184 MB, matches eager (AR@100 0.593 vs 0.592). Jetson not measured (AGX Orin similar class, Nano ~4x slower).
- **Weak points**: only works at 960 (768: 0.385, 640: 0.219, 480: 0.10 AR@100; no cheaper point without fine-tuning); the score ranks poorly against COCO labels (class-less AP50 0.40 vs 0.74 for D-FINE: parts and unlabelled things rank as high as objects, so the threshold is per scene); one box per patch, host NMS required; **bilinear resize is mandatory**: `INTER_AREA` enlarging (nearest-like) gives AR@100 0.474 vs 0.593, and `nvinfer`'s `scaling-filter` defaults to nearest (deepstream-ovd's nvinfer config does not set it; `ovd/1` has no field for it).
- **Worse or slower**: Grounding DINO tiny `object.` 0.584 AR@100 at 261 ms eager; MM-Grounding-DINO tiny 0.522; OmDet-Turbo `object` 0.566 at 54 ms; OWLv2 text "a photo of an object" 0.494; self-trained-only OWLv2 0.513.
- **Versus SAM3 learned prompt** (420): `voc_t8` unseen AR@100 0.426 / R@0.5 0.666, `all_t8` 0.447 / 0.708, against OWLv2 0.627 / 0.872; SAM3 ranks better (AP50 0.47 vs 0.40; top-3 boxes on a labelled object 0.67 vs 0.57) and gives masks. The README's "AR@100 0.75" for the prompt is `score.py`'s R@0.5.
- **Licence filter** (checked 2026-12-21): out = CutLER/VideoCutLER (CC BY-NC-SA), GGN (CC BY-NC), FreeSOLO (NVIDIA non-commercial), YOLO-World (GPL-3.0), YOLOE / Ultralytics / FastSAM (AGPL-3.0). Usable: OWLv2, Grounding DINO, OmDet-Turbo, SAM/SAM 2, OLN (VOC->non-VOC AR@100 ~33), LDET (30.9), UDOS (33.5), GOOD (39.3, best of the trained-on-VOC family), RT-DETR/D-FINE/RF-DETR (Apache-2.0).
- **Next if wanted**: run the 960 engine in deepstream-ovd `run_baked.py` (class `object`, bilinear scaling filter) and set the threshold on real frames; for <10 ms, distil it into a one-class D-FINE-S/M (pseudo-boxes from the 960 engine on unlabelled frames plus Objects365/V3Det collapsed to one class); this needs a non-COCO test set (LVIS rare, own footage).
- Protocol: `objectness/score.py` (R@0.5, AR@10/100, class-less AP50; seen/unseen by turning the other subset into crowd regions), `run_hf.py` (eager runner), `export_owlv2.py` (ONNX -> engine + manifest, `eval`).

## 5. Boxes at imgsz != 1008: grid and size patch (`box_fix/`)

**Verdict: shipped (`fix = true`).** The checkpoint was trained at a 72 x 72 grid only; at another grid H the stock decoder puts boxes toward the top-left and too small (width -14% at 336-504, -11% at 700, +8% at 1260). `fix.py` patches the decoder at import, both the identity at H = 72:
1. **Grid**: `Sam3DetrDecoder._get_coords` returns `arange(H)/(H-1) * 71/72` (centre; the stock code stretches the end to 1).
2. **Size**: the w, h part of the reference-box sine embedding is given in cells / 72 (`w x H/72`; switch `fix.BOX_SIZE_FIX`). Grounded, not fitted: only w, h matter; mis-stating the size by 72/H at 1008 reproduces the shrink of grid H (width bias by box size -35.8 / -25.4 / -15.9 / -9.2 / -2.8% against -22.6 / -27.6 / -21.5 / -11.6 / -6.4% for stock at 420).

- **Effect at 420** (300 COCO images, person/car/dog/cup, against the stock 1008 detections; scripts `residual.py`, `residual_vs1008.py`): width bias -14.1 -> -4.3% (median -11.3 -> -1.6), IoU 0.764 -> 0.810, lost 63 -> 51%, invented 494 -> 251. 336: -14.9 -> -4.4%; 672: -12.1 -> -3.4% (IoU 0.795 -> 0.868); 1260 +8.2 -> +0.8%. Height follows at half the size; the centre shift of 4-6% of the box is gone (<1%). At 1008 `fix = true` is not exactly stock only through the RoPE (section 6): IoU 0.959, 7.6% under score 0.5, 84 appear.
- **Residual**: no size bias on objects wider than ~4 cells at any size. What is left is a bias on small objects (420, 1008 width 0-32 / 32-64 / 64-128 px: -20.2 / -10.0 / -4.7%; 700: -7.0 / -3.5 / -2.0%) and extra lost objects. The pixels and the ViT are not the cause (a 420 image pasted into a grey 1008 canvas has no bias; ViT at 72 with the DETR stage cropped to 30 gives back the native numbers): it lives in the DETR encoder + decoder attending over 900 tokens instead of 5184, so no grid-derived constant can remove it.
- **`pad72` (not shipped)**: run the DETR stage over the trained 72 x 72 field with the small grid's ViT features in one corner and the grey-1008 ViT features around them. Removes the bias at 336 / 420 / 700 (width +0.2%, IoU 0.795 -> 0.863 at 336, 0.810 -> 0.886 at 420, 0.875 -> 0.914 at 700, lost 51 -> 37% at 420) at 1.5-3x eager head time (420: 1 row 61 -> 92 ms, 4 rows 74 -> 226 ms); needs padded fpn0/fpn1, grey maps as constants, boxes x 72/H clamped, masks cropped; TensorRT cost unmeasured. Worth trying if small objects at low imgsz matter.
- **Dropped** (420 against 1008): RPB deltas in cells / 72 (overshoots +10%, every size); query centre and keys both in the 72 frame (no change); the whole decoder in the 72 frame (lost 70%); DETR-encoder positions in the 72 frame (loses objects); global RoPE in cells / resampled absolute embedding (no change); a constant w/h bias on the box head (right at 420, +4.7% at 700, +7.9% at 1008); the width error left after the fixes depends on size in patches, so no constant is grounded (only a larger imgsz helps). SAM3.1 (multiplex checkpoint, other architecture) shows the same shrink but is not supported.
- `box_fix/compare_bus.py` draws bus.jpg against the 1008 model.

## 6. ViT patch size, window, RoPE and imgsz (`window/`, `rope/`)

**Verdict: shipped as `fix = true`**: the 24-patch window stretched over the grid instead of padded, windowed layers positions 0..w-1, global layers `interp`; same accuracy, 25-35% faster at 420.
- **Patch count decides, not patch size**: at grid H = 50, 700 px/patch 14 and 1000 px/patch 20 give AP@0.5 0.837 / 0.834; at 420, patch 10 (H = 42) 0.788 vs 0.655 for patch 14 (H = 30), the same as resizing to 588. Patch stays 14; resampled patch embeddings dropped.
- **Padding**: 28 of 32 layers attend in 24 x 24 windows (3 x 3 at 1008), layers 7, 15, 23, 31 are global. Stock pads the grid to a multiple of 24 with zero keys and TensorRT time follows the padded grid (steps at H 24 / 48 / 72). Stretched window vs padded stock, TensorRT person b1: 420 88.0 -> 63.6 ms, 448 90.2 -> 67.3, 700 203.5 -> ~150; at 336, 672, 1008 the two are the same graph.
- **Window rule** (`VIT_WINDOW = "auto"`): n = max(1, H // 24) windows per side of max(24, ceil(H / n)); below 336 one padded 24-window (pad tokens help there: +0.023 at 280); 336-658 one global window; 672-994 2 x 2; 1008 3 x 3. Windows under 20 patches lose accuracy (16-18: -0.02 AP50); from 20 up within noise; 24 is the floor. A remainder of up to n-1 patches is zero-padded, not masked. Masked pad keys and sliding windows: within noise, dropped.
- **RoPE**: windowed layers are trained with positions 0..23. The layer's own `precompute_positions(w)` squeezes any window into 0..24, which wrecks small windows (w10: AP 0.655 -> 0.283; w14: 0.771); positions 0..w-1 give 0.603 / 0.802 at w10 / w14 on the same setup and are the identity at w24. Global layers are trained with 72 positions squeezed into 0..23.67; positions beyond the trained range are harmless.
- **RoPE survey** (`rope/survey.py`, stock 1008, 12 images; `box_fix/residual.py 1008s:ship --vit ...`, 300 images): Q/K energy per rotary band is the same in both layer kinds (high / mid / low: windowed 0.34 / 0.27 / 0.39, global 0.39 / 0.26 / 0.35), so "global layers keep Q/K in the low bands" is wrong. Global layers attend far (mean 27 cells, 69% beyond 12) and a stretched step changes their attention more (total variation 0.41 at x3 vs 0.27 at x2.4), yet the output of both kinds moves equally (|delta|/|output| 0.40 vs 0.38). A wrong step in 4 windowed layers (x2.4: IoU 0.963, lost 5.4%, AP 0.707) costs what x3 in the 4 global layers costs; in all 28 windowed layers it destroys the model (x2.4: lost 52%, AP 0.501; off: AP 0.047). **The damage is the number of layers with a wrong step, not the layer type.** Global step against stock 1008 (IoU / lost / invented / AP): 1 0.959 / 7.6% / 84 / 0.703; 1/4 0.979 / 4.0% / 39 / 0.707; positions all 0: 0.939 / 13.1% / 79 / 0.691. At 672 every step is within 0.01 AP (interp 0.487, 1/3 0.477, 1 0.478), off 0.449. The error grows with the distance from 1/3, so `interp` (24/H, 1/3 at 1008) is never worse; step 1 (used before) costs 0.959 IoU at 1008 for nothing.
- **Checks** (`window/engines/check_export5.log`, `fwd_cmp.log`): the default forward is bit-identical to the matching eager research configs at 280, 420, 588, 700; `fix = false` is bit-identical to the pre-2026-12 export with box patches off. `window/window_attn.py` has the masked/sliding variants; research scripts that set windows pin `fix.VIT_WINDOW = "24"`.
- **Speed at 420** (TensorRT, person): stock 90 -> 67 ms b1, 328 -> 215 ms b4; 5-class engine b1 133-139 -> 98-102 ms, b4 503-528 -> 331. The box patches cost nothing; all the speed is the window.

**The three fixes at 420, one by one** (300 images, person/car/dog/cup, eager, against the stock 1008 detections; AP against COCO labels, which this ranking does not use; grid = 71/72 grid, size = box x H/72, window = stretched window + positions 0..w-1; off = stock):

| grid | size | window | IoU | lost | invented | w bias | h bias | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| | | | 0.764 | 63.5% | 494 | -14.1% | -7.7% | 0.275 | 0.498 |
| x | | | 0.788 | 62.6% | 484 | -13.5% | -6.8% | 0.310 | 0.515 |
| | x | | 0.769 | 54.1% | 294 | -3.6% | -2.8% | 0.348 | 0.634 |
| x | x | | 0.804 | 51.2% | 256 | -4.4% | -2.4% | 0.432 | 0.660 |
| | | x | 0.759 | 62.4% | 480 | -14.5% | -7.7% | 0.282 | 0.507 |
| x | | x | 0.787 | 61.9% | 472 | -13.7% | -6.8% | 0.315 | 0.522 |
| | x | x | 0.770 | 53.1% | 292 | -3.6% | -2.6% | 0.355 | 0.643 |
| x | x | x | 0.810 | 50.9% | 251 | -4.3% | -2.2% | 0.439 | 0.669 |

The size patch carries the bias (-14 -> -4%), halves the invented boxes and is worth +0.073 AP alone; the grid patch moves IoU more (removes the top-left shift) and adds +0.084 AP on top of size (together +0.157, more than the sum). The window changes IoU / lost / invented by at most 0.005 / 1.1 points / 14: a speed fix.

**AP and fidelity at 336, 672, 1008** (same set; stock = `fix = false`; IoU by 1008 box width 0-32 / 32-64 / 64-128 / 128-256 / 256+ px):

| imgsz | fix | IoU | lost | invented | w bias | h bias | IoU by size bin | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| 336 | stock | 0.743 | 72.5% | 534 | -14.9% | -7.8% | .60 .55 .63 .72 .83 | 0.228 | 0.392 |
| 336 | fix | 0.795 | 61.3% | 301 | -4.4% | -1.4% | .60 .65 .74 .83 .89 | 0.361 | 0.565 |
| 672 | stock | 0.795 | 27.5% | 196 | -12.1% | -6.9% | .63 .71 .83 .90 .94 | 0.487 | 0.790 |
| 672 | fix | 0.868 | 26.3% | 108 | -3.5% | -1.6% | .75 .83 .90 .93 .96 | 0.618 | 0.874 |
| 1008 | fix | 0.959 | 7.6% | 84 | 0.0% | -0.1% | .94 .96 .97 .98 .98 | 0.703 | 0.903 |

The lost objects are small ones: at 672 (fix) 51% of those under 32 px and 30% of 32-64 px at 1008; at 336 96% and 81%. 672 costs AP50 0.874 vs 0.903 at 1008 for ~2.3x less ViT time.

## 7. Sub-block pruning (`prune.py`, `prune/`)

**Verdict: per config through `prune.py`, ~6 sub-blocks for 6-8% speed at ≤ 0.01 AP50; no fixed list ships.** `prune.py <config> --images DIR` ranks the 64 ViT sub-blocks on your images against the unpruned model's own detections (no labels), keeps blocks while the mean same-object score drop stays under `--max-drop` (0.02) with nothing gone or invented, writes `<config>_pruned.txt`. A pruned sub-block is replaced by zero (residual only). No retraining.
- **Cost per block**: ~1.3% of the time (0.85 ms of 65 at b1, 2.9 ms per batch of 4), the same at 420 and 700, 1 class or 4. 6 blocks = -8% (1 class), -6% (4 classes).
- **The fixed 16-block list** (old `--prune`, ranked on person/car/chair): -20% time, but AP50 -0.03 on person (420), person+fix -0.031, car -0.059, chair -0.068, **dog -0.252 with 20 invented boxes**: which blocks a model can lose depends on the classes. Loss is scores falling on small/middle objects (14-56 px at 420), boxes stay; lowering the threshold gets recall back, not precision. Dropped for per-config ranking.
- **End to end** (20 images for person, 24 for person+dog+cat+car, 420): both lists stop at 6 sub-blocks (late MLPs and `attention:25` cheapest); no object gone or invented for k ≤ 6, 4-class k6 AP person +0.001, dog -0.012 [-0.035, +0.006]; k = 8 passes the limit (gone 2, invented 2, AP -0.024), so the rule is the right stop. **The ranking set matters more than k**: the 20-image person list cost -0.009 (significant) at 2 blocks, the 128-box mixed list cost nothing; rank on 20+ images with the deployment's class mix.
- **At 700 pruning costs less** (16 blocks: AP50 -0.009 vs -0.030 at 420, score -0.04 vs -0.07): the low 420 numbers were the resolution (700 finds 558 of 685 people, 420 finds 430). A pruned 700 engine (150 ms) is far more accurate than an unpruned 420 one (84 ms).
- **DETR encoder/decoder blocks: no.** Some are harmless alone but cumulate (10 ViT cuts + 4 DETR cuts: score 0.74 -> 0.63) and all 18 saved 1.2 ms of 84. The ViT damage is cumulative and layers 19-31 are interchangeable (~-0.006 score per block whatever the choice); early layers and global layers 7, 15 rank last. Neck, mask head, text encoder have no residual sub-blocks.
- **Open**: ranking at 1008 and for other classes; mean ablation (replace a block by its mean output instead of 0).

## 8. Masks (`mask_fix/`)

**Verdict: shipped, both fixes.** 420 `person` engine through the parser on COCO: mask IoU vs GT 0.545 -> 0.675, area vs GT 0.65 -> 0.87; boxes and scores unchanged.
- **No shift in the model**: the full-resolution mask centroid is within 0.004 of the box (≤ 0.5 px at 420) of GT and of the 1008 stock mask; the 420 engine's 36 x 36 masks match eager (IoU median 0.996).
- **The shrink was the DeepStream parser** (`NvDsInferParseSAM3Full`): it cut whole cells floor(x1)..ceil(x2) and stretched them over the box (area 0.64-0.75 of GT, 5-10% margin on every side). Now it samples the mask bilinearly over the exact box at ceil(box cells x 2) (x1 loses 0.014 IoU, x4 gains 0.002). Engines from the parser fix need only `libnvdsinfer_sam3.so` rebuilt.
- **Prompt cross-attention**: `Sam3MaskDecoder` lets the DETR image tokens attend to the prompt before the pixel decoder; the wrapper had skipped it. With it the wrapper equals transformers' `Sam3Model` at 1008, fix off (`mask_fix/hf_check.py`: mask IoU 0.999-1.000, without 0.943-0.980); area 0.905 -> 0.942, IoU +0.019. Cost < 1% of the forward; it cannot move boxes or scores (engine AP50 0.666 both).
- **Left**: the 36 x 36 output costs 0.07-0.09 mask IoU against full-resolution logits (most at 1008 and on small objects); a larger mask changes the contract. Masks against the 1008 masks are not yet measured.

## 9. Where the time goes (`profile/`)

**Verdict: measured, nothing changed.** TensorRT, 420 b1: the ViT is 61-78% of the time (windowed 54-68%, global 7.5-10%), the DETR decoder 13-19%, encoder 3-9%, mask head 3-6%, FPN 2%. `--dumpProfile` adds 12-26% overhead (block times scaled to the unprofiled median).

| block (TensorRT) | 420 b1 1 class | 420 b1 4 classes | 420 b4 1 class |
|---|---|---|---|
| ViT, 28 windowed layers | 37.1 ms (60.8%) | 42.7 (53.8%) | 144.9 (67.8%) |
| ViT, 4 global layers | 5.4 (8.8%) | 6.0 (7.5%) | 20.8 (9.7%) |
| FPN neck | 1.2 (2.0%) | 1.3 | 4.8 |
| DETR encoder | 3.1 (5.1%) | 7.0 (8.8%) | 6.9 |
| DETR decoder + heads | 11.7 (19.1%) | 14.1 (17.8%) | 28.1 |
| mask head (all) | 1.7 (2.7%) | 5.0 (6.4%) | 5.7 |
| total (GPU compute median) | 61.0 | 79.3 | 213.9 |

- The decoder is launch-bound (eager ~50 ms for 8-33 GFLOP; TensorRT fuses ~485 Myelin kernels and still spends 12-14 ms, the most per FLOP). Eager 1008: windowed ViT 69%, global 13%. At 420 a global layer costs the same as a windowed one (one window); at 1008 1.4x. Execution context 813 MiB (1 class) / 490 (4 classes), weights ~920 MB.
- **No gain, tried**: heads on the last decoder layer only (AP identical, ONNX not smaller, time within 2-3%: TensorRT already dropped the unused layers); CUDA graphs (`trtexec --useCudaGraph`, b1 78.5 vs 78.9 ms; nvinfer has no switch for it).
- **Worth trying**: the ViT is the bill: `prune.py`, a smaller imgsz, a distilled or INT8 ViT (INT8 is outside the FP16 rule: needs the user). Detections-only (no mask head) would save ~1.7 of 61 ms at 1 class, ~5 of 79 at 4 classes (estimated, no engine built).

## 10. `text` as split engines (`ovd/2`)

**Verdict: shipped** (the one-engine `text` / `ovd/1` export was removed: commit `d897e54`). `vit.engine` (`pixel_values` -> `fpn0-2`, once per image), `head.engine` (DETR encoder + decoder + mask head over rows = (image, class) pairs, 5.7 ms per row at 420), `text_encoder.engine`. The host repeats an image's features once per class its camera uses.
- **Why**: the one-engine `text` always computed 5 slots (~100 ms at b1 whatever the use) and a class change in `nvinfer` reloaded the 968 MB engine (11-15 s stall, wrong labels ~4 s). Prototype in deepstream-ovd on 2 file cameras (interval 2): 45 fps with masks (51 without) against ~29; a class change 0.2 s for known classes, 6.6 s for new ones (the 711 MB text encoder loads on demand), no stall.
- **Checks** (420, FP16): PyTorch unsplit vs backbone + head bit-identical (`tools/check_split.py`, 6 images x 3 prompts); engines vs PyTorch on rows with score > 0.3: box 0.22 px, score 0.009, mask 0.009; text features max abs 0.015; COCO person AP50 baked 0.666, old text 0.665, split 0.664 ([-0.009, +0.005] vs single).
- **Head memory** (`tools/bench_head.py`): the context asks for the scratch of the largest profile shape, not of the rows used: `max_rows` 20 / 12 / 8 / 4 = 978 / 592 / 390 / 208 MiB (~48 MiB per row). Time per call: R = 1 10.0 ms, 2 14.2, 4 23.4, 8 46.0, 12 67.6, 20 112 (5.7 ms per row + 4). `--memPoolSize=workspace:32/128` fails to build. `max_rows` is a config key (default 8 = 4 cameras x 2 classes; `opt_rows` 4); rows are summed over the cameras of one batch.
- `nvinfer` sets `bInferDone` only for detector, classifier and segmentation networks and `nvtracker` needs it, so the backbone runs as a detector with a stub parser; `output-tensor-meta` + `disable-output-host-copy` keep the features on the GPU for the probe.

## 11. External text: live classes in a `baked` engine (`plugin/`, 2026-12-21)

**Verdict: prototype, works.** `classes = external:K` exports a `baked` engine (`ovd/1`) whose K text slots come from the TensorRT plugin `OvdExternalText` (`plugin/external_text.cpp`): the host calls `ovd_set_text(feat fp16 [k,32,256], mask bool [k,32], k)` (host or device memory, slots past k score 0), the next inference uses it; stock `nvinfer`, no rebuild, no reload.
- **Checks** (420, K = 4, 50 val images, `tools/check_external.py`): same features as a baked engine -> bit-identical; live switch to car,truck (k = 2) vs a baked K = 2 engine IoU 0.98, score 0.002; switch back bit-identical. Speed equal to baked (`tools/bench.py --plugin`): b1 78.1 vs 77.8 ms, b2 141.7 vs 142.1. `ovd_set_text` 0.5 ms.
- **DeepStream** (deepstream-ovd `run_external.py`, 2 cameras, interval 0): 13.6 vs 13.8 fps for baked; known classes switch in ~0.5 s (mostly a device-wide sync in the app), new ones ~8 s (text encoder load), no stall. 1-2 in-flight frames per camera get the new labels on the old features (no generation tag in this path).
- **Dropped: dynamic k** (`external:K:dynamic`, DETR on only k rows via a data-dependent slice): TensorRT 11.5 does not build it ("Could not find any implementation for node {ForeignNode[ONNXTRT_Broadcast.../Sigmoid]}", also at max batch 2). Empty slots cost ~6 ms each, so pick K to fit.
- **Open**: the plugin `.so` is built into `output/plugin_build/` (`cmake -S plugin -B output/plugin_build && cmake --build output/plugin_build`), not shipped with the engine; the label race above; two `ovd_set_text` within one in-flight run can overwrite a buffer being read.

## 12. Dropped directions not covered above

- **Decoder queries in the text space** (could one prompt-free pass name classes by dot product with the 80 names): top-1 right 0-2.6% (chance 1.3%): the queries do not live in the text space (`git show 216c018:research/query_text_space.py`); the trained-slot version is section 2.
- **imgsz not a multiple of 14, tiny grids (H = 1-3), grid shapes per stage**: probes from 2026-10 with no written result; `--imgsz` is trimmed to a multiple of 14, 280 is the measured minimum.
- **One-off visualisers on coco128 / bus.jpg**: replaced by `tools/compare.py` and `tools/vis.py` on COCO val2017.
- **Not measured**: `text` accuracy with the current defaults beyond person; the DeepStream pipelines on TensorRT 11.5; 1008 as a TensorRT engine for the profile; non-square inputs and 960/p20 vs 672/p14 box tightness.
