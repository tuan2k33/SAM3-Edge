# Notes

The research record of this repo, by topic: what holds, what was tried and dropped (key number, reason), what is open. Usage is in the [README](../README.md). Scripts behind a shipped decision sit next to this file (`box_fix/`, `window/`, `rope/`, `mask_fix/`, `prune/`, `profile/`, `prompt_free/`, `objectness/`, `saco/`, `aspect/`, `compound/`); reusable tools are in `tools/`; dropped scripts are in git (`git show 216c018:<path>`).

Setup unless noted: RTX 3050 Ti 4 GB laptop, WSL2, TensorRT 11.5, FP16. Timings repeat to about ±10% (the laptop throttles above ~75 C). Accuracy sets: COCO val2017, 300 images with person/car/dog/cup (`box_fix/residual.py`) unless noted.

## Decisions in force

| Topic | Decision | Why (section) |
|---|---|---|
| Reference | fixes are judged against the stock 1008 model's own detections; COCO labels only describe the 1008 model (AP 0.706, AP50 0.903) | SAM3 is a general model, the goal is its 1008 behaviour at a smaller size (2) |
| imgsz | default 672; recommended 336 / 672 / 1008 | whole 24-patch windows: the ViT runs as trained (1) |
| ViT | windowed layers positions 0..w-1; global layers `interp` (step 24/H) | the damage is the number of layers with a wrong step; `interp` is stock at 1008 (1) |
| Boxes | up to 1008: the DETR runs in its trained 72 x 72 frame, the cells around the image as a few averaged grey tokens; over 1008 is refused | the DETR reads sizes in cells of a 72 frame; +0.02-0.03 AP for +0.5% time at 672 (2) |
| Classes | one slot per class, N classes = N DETR passes | nothing training-free puts N classes in one slot (4) |
| Prompt-free | official: empty `classes` = learned 8-token prompt `prompts/object.pt` | only training gives usable scores (5) |
| Precision | FP16, strongly typed, `pixel_values` fp32 | (7) |
| Input shape | square, at most 1008, any frame stretched into it | as trained; a letterbox wastes patches (8); a non-square input saves time at best (1), dropped 2026-12-22 for one simple path |
| Masks | 36 x 36 output, parser bilinear over the box | at 672 as good as at 1008 for the same object (3) |
| Live classes | `text` (`ovd/2`) = a baked engine with K plugin slots, a few K prebuilt (1, 2, 4), one shared text encoder | baked speed in stock `nvinfer`, 1.3 GB less VRAM than the three-engine split; the split paid only the rows in use but filled 3.9 GB of a 4 GB GPU (4) |
| Baked export | refit of a cached shell engine | same detections, under a minute per class set (7) |

## 1. Input size and the ViT (`window/`, `rope/`)

SAM3's ViT (patch 14) has 28 windowed layers (24 x 24 windows) and 4 global ones (7, 15, 23, 31), 2D RoPE (16 frequencies per axis). It was trained at 1008 (grid 72 = 3 x 3 windows).

**Patch count decides, not patch size**: at grid 50, 700 px / patch 14 and 1000 px / patch 20 give AP50 0.837 / 0.834; at 420, patch 10 (grid 42) 0.788 vs patch 14 (grid 30) 0.655, the same as resizing to 588. Patch stays 14. Boxes too: at grid 48, 960 / patch 20 (kernel `pi` or `up`) against 672 / patch 14, person, 300 images: IoU to the label 0.843 / 0.842 vs 0.842, width error -4.3 / -4.1% vs -4.1%, AP50 0.830 / 0.837 vs 0.832, same time (1008: IoU 0.866, -2.2%, AP50 0.874). The extra pixels give nothing the grid cannot carry.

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

**Non-square input** (removed 2026-12-22, the user's call: square only; last commit with it `c803309`. `aspect/`; `imgsz = WxH`, RoPE step 24/min(Hp, Wp) on both axes). 300 COCO images cropped to a 16:9 centre band, person/car/dog/cup, against stock 1008 square on the same crops (`aspect/aspect.csv`):

| input (grid across x down) | pixels | AP | APs | IoU vs 1008 | lost | invented |
|---|---|---|---|---|---|---|
| 1008 stock (72 x 72) | 1.02 M | 0.676 | 0.480 | 1 | 0 | 0 |
| 952 (68 x 68) | 0.91 M | 0.667 | 0.460 | 0.926 | 9.4% | 4.9% |
| 1344x672 (96 x 48) | 0.90 M | 0.648 | 0.415 | 0.886 | 10.0% | 6.2% |
| 1176x672 (84 x 48, the true 16:9) | 0.79 M | 0.651 | 0.419 | 0.900 | 10.7% | 5.7% |
| 1008x672 (72 x 48) | 0.68 M | 0.644 | 0.380 | 0.917 | 11.1% | 4.1% |
| 672 (48 x 48) | 0.45 M | 0.588 | 0.267 | 0.866 | 21.5% | 6.7% |
| 476 / 672x336 | 0.23 M | 0.453 / 0.454 | 0.063 / 0.060 | 0.820 / 0.833 | 45% | 11% |

- The rows of patches cap it: at 48 rows, 72 -> 84 -> 96 columns lift AP only to ~0.65 and APs to ~0.42; 952 gets past it with 68 rows. Extra columns buy almost nothing.
- Invented boxes follow the object shape against training, not the grid: SAM3 saw images stretched to 1008 x 1008 (the processor resizes without keeping the aspect; most sources are 4:3, so objects squeezed to ~0.75 across). A 16:9 frame squeezed mildly (1008x672, 0.84) invents the fewest boxes of all (4.1%), the true aspect 5.7%, stretched across (1344x672, 1.125) 6.2%.
- Nothing in the model is broken. The 4 global layers are not the cause: confining them to squares of the short side (the ViT then runs exactly as side-by-side square passes) is worse at 1344x672 (AP 0.635, invented 7.7%) and 1008x672 (0.634). Per-axis RoPE (0.650) and padding 16:9 to 2:1 (0.645) change nothing.
- Two square passes (two 672 crops at the frame edges, boxes merged by NMS) are the worst: AP 0.458, APl 0.559, invented 21%: objects on the seam come out as halves. They lose the fewest objects (8.4%), having 400 queries on the frame against 200.
- At 0.23 M pixels 672x336 (48 x 24, whole trained windows) is the better pick over 476 (34 x 34, stretched windows): AP 0.454 vs 0.453, IoU to 1008 0.833 vs 0.820, invented 10.8 vs 11.5%, same time; but 24 rows lose 45% of the objects (APs 0.06), so only for large, near objects.
- **A window per axis** (2026-12-22; the table above used one square window from the short side, which zero-pads the long side: 12-17% empty tokens at 896x504, 1120x630, 1176x672, 1274x714, 1344x756; 0-4% now). Window h x w = `resolve_window` of each axis, positions 0..h-1 and 0..w-1. A speed fix: 896x504 154.8 -> 143.4 ms (TensorRT b1), accuracy that of the stock padded 24-window (896x504 AP 0.645 vs 0.649, lost 21.8 vs 20.4%, invented 5.8 vs 5.9%). 420, 672, 1008, 1008x672 and 1344x672 are bit-identical to before.
- **Global RoPE step, retried 2026-12-22**: `interp` = 1/n for n windows of 24 per side. Following stretched windows with 1/n per axis: 420 AP 0.464 -> 0.456, 952 0.705 both, 896x504 0.645 -> 0.647 with 1% more lost. The trained 1/3 at every size: 672 0.672 -> 0.667, 1008x560 0.687 -> 0.672. `interp` stays.
- For 16:9 video (before the frame; now 1008x560 has the AP of 1008x672 with 17% fewer pixels, section 2): 952 or 1008 square for accuracy; 1008x672 for speed (25% fewer pixels than 952, eager 150 vs 209 s on the set, the fewest invented boxes, -0.02 AP, the loss in small objects); never 1344x672 (the pixels of 952, worse on every count). TensorRT, person, batch 1 / 2: 672 138.6 / 258.0 ms, 1344x672 277.0 / 540.7 ms, 952 297.6 / 559.9 ms, 1008 318.9 / 625.6 ms.

Checks: the default forward is bit-identical to the eager research configs at 280, 420, 588, 700 (`window/engines/check_export5.log`); `fix = false` is bit-identical to the pre-2026-12 export.

## 2. Boxes at imgsz != 1008 (`box_fix/`)

**The DETR frame** (`fix.DetrFrame`, 2026-12-22; both sides up to 1008). The DETR encoder and decoder only ever saw 72 x 72 cells, so what a token says about size (the object is 10 cells wide) and its coordinates (10/72) agree only there. The image tokens take the positions of the cells in the middle of a 72 x 72 frame (the 200 queries all start at 0.38-0.63 of it), and the cells around them hold the features of a grey image. Those are nearly equal, so each 8 x 8 block is one mean token with + log 64 on its attention score (m equal tokens in a softmax = one token + log m): 60 extra tokens at 672, 36 at 1008x560, instead of 2880 and 2304. In this frame the grid and size patches below are the identity. At 1008 nothing is added (scores identical to stock, 150 images).

150 images, 16:9 crops, against stock 1008, eager:

| run | tokens in the DETR | AP | APs | IoU | lost | invented |
|---|---|---|---|---|---|---|
| 672, grid + size patches | 2304 | 0.649 | 0.377 | 0.887 | 20.6% | 6.1% |
| **672, frame (shipped)** | 2364 | 0.677 | 0.441 | 0.908 | 16.2% | 5.7% |
| 672 image on a grey 1008 canvas, stock SAM3 (what the arithmetic can give at this object size) | 5184 | 0.679 | 0.447 | 0.913 | 14.1% | 5.0% |
| 672 image enlarged to 1008, stock SAM3 (loss of image detail only) | 5184 | 0.704 | 0.498 | 0.971 | 2.4% | 2.9% |
| 1008x560, grid + size patches | 2880 | 0.663 | 0.392 | 0.897 | 17.4% | 4.8% |
| **1008x560, frame (shipped)** | 2916 | 0.682 | 0.423 | 0.910 | 12.5% | 4.0% |

The emptier the frame, the larger the gain (same set, before -> with the frame; 336 before is still the 71/72 grid):

| input | extra tokens | AP | lost | invented |
|---|---|---|---|---|
| 336 | 72 | 0.345 -> 0.545 | 62.0 -> 40.8% | 18.1 -> 4.7% |
| 420 | 78 | 0.464 -> 0.606 | 47.9 -> 31.5% | 11.9 -> 4.3% |
| 1008x672 | 36 | 0.683 -> 0.681 | 10.6 -> 9.0% | 4.3 -> 4.1% |
| 952 | 36 | 0.705 -> 0.703 | 9.2 -> 8.5% | 4.8 -> 5.1% |

The last two are within noise. The tables further down and in section 1 were measured before the frame.

TensorRT b1: 672 137.6 -> 138.3 ms, 1008x560 177.9 -> 178.5. Engines on 300 COCO images, person, 672 (`tools/compare.py`): AP@0.5 0.833 -> 0.863, recall 0.807 -> 0.831, wrong boxes 159 -> 128 (1008: 0.876, 0.844, 162). Mask IoU against GT 0.846 -> 0.849. The prompt-free slot, whose tokens were trained on the old decoder, loses a little (120 images, all COCO objects: AP50 0.608 -> 0.583, recall 0.872 -> 0.860; 1008 0.640): retrain `prompts/object.pt` to get it back.

| Tried (672 unless noted) | Result |
|---|---|
| the 72 frame without tokens around the image ("fix the scale only") | AP 0.576, lost 27.1%; image centred 0.565 / 27.3%; queries started inside the image 0.559 / 40.4%; 1008x560 centred 0.657 / 18.8% |
| grey tokens in the encoder only / the decoder only | 0.545, lost 27.3% / 0.663, lost 23.2%: the decoder gains most, both are needed |
| block side 4 / 8 / 12 (image centred), 24 (corner) | AP 0.679 / 0.675 / 0.667, 0.617 with 180 / 60 / 20 / 5 tokens |
| image in the corner instead of the centre (block 4) | 0.672 vs 0.679; 1008x560 0.687 vs 0.692 |
| all 2880 grey tokens (`pad72`) | 0.680, lost 16.5%: no better than 60 |
| the 48 x 48 tokens split into 72 x 72 before the DETR (copied / bilinear / bilinear + size patch) | 0.453 / 0.509 / 0.587, lost 31-34%, small boxes 23 / 23 / 9% too narrow, 5184 tokens: the size of an object is also in what the ViT wrote into the tokens, not only in the coordinates |
| no extra token, more units in cells / 72 on top of the grid + size patches (0.649): RPB / encoder positions / both | 0.647 (small boxes +9%) / 0.555 / 0.545 |
| grey states frozen per encoder layer (from an all-grey image) instead of tokens | boxes right, scores collapse: lost 59% at 0.5, 95% of them still there below it |
| other fillings: grey tokens + noise (0.1 / 0.5 std), noisy grey image (0.1 / 0.5), black image | 0.676 / 0.675, 0.682 / 0.677, 0.683: within about 1 point of grey (0.676) on lost and invented, kept grey |

**Where the 72 sits** (2026-12-22, 672 in the frame, one part broken at a time the way a 48 grid would; 150 images, frame = AP 0.676, lost 16.2%, invented 5.7%):

| part | AP | lost | invented | effect |
|---|---|---|---|---|
| w, h into `ref_point_head` x 1.5 | 0.517 | 17.2% | 6.5% | small boxes 20% too narrow |
| RPB deltas x 1.5 (`box_rpb_embed_x/y`) | 0.566 | 16.3% | 7.0% | small boxes 17% too narrow |
| encoder positions stretched over the frame | 0.601 | 31.0% | 3.6% | scores fall below 0.5 |
| box centre, or decoder key positions, stretched | 0.676 / 0.674 | 15.5 / 16.2% | 5.3 / 5.4% | none |
| grey hidden from the image tokens in the encoder | 0.682 | 22.3% | 3.8% | scores fall |
| grey hidden from the queries in the decoder | 0.577 | 20.6% | 12.0% | invented boxes, small objects |
| grey hidden everywhere | 0.565 | 27.3% | 10.1% | box size still right |
| grey keeps its attention share but its values are zeroed | 0.482 | 42.8% | 8.2% | the content matters, not only the softmax share |

So the unit is in three known places and a formula converts it; the need for tokens in the rest of the frame is spread out: hiding grey in any single layer of the encoder or the decoder moves AP by at most 0.006, and 24-32% of the attention goes to it (59-75% for the presence token). No weight to edit for it. Dropping the extra tokens without losing accuracy would need training (untried; the image self-attention and the query-to-image attention, 3.2 M of 22 M parameters, are where to start).

**The two decoder patches** (removed 2026-12-22, the user's call; the frame made them the identity up to 1008). At grid H != 72 the stock decoder puts boxes toward the top-left and too small (width -14% at 336-504, -11% at 700, +8% at 1260). `fix.py` patched the decoder, both the identity at H = 72. Both were needed without the frame: 672 AP 0.649 -> 0.573 without the grid, 0.512 without the size, 0.487 without either.
1. **Grid**: `Sam3DetrDecoder._get_coords` returned `(i + 0.5)/H - 0.5/72`: training gives the patch centred at `(i + 0.5)/72` the coordinate `i/72`, and this keeps that half-patch offset at any H (stock: `i/H`, which moves the offset with H). Until 2026-12-22 it was `arange(H)/(H-1) * 71/72`, which only matches the two ends; the tables below were measured with it. Centre against 71/72 (150 images, 16:9 crops, against stock 1008): 672 AP 0.633 -> 0.649, APs 0.344 -> 0.377, IoU 0.873 -> 0.887, invented 7.0 -> 6.1%; 1344x672 AP 0.687 both, APs 0.444 -> 0.470, invented 7.5 -> 7.1%. Plain `(i + 0.5)/H` (tried 2026-08) is worse than stock: it is off by half a patch at 72 too.
2. **Size**: the w, h of the reference-box sine embedding in cells / 72 (`w x H/72`). Grounded, not fitted: mis-stating the size by 72/H at 1008 reproduces the shrink of grid H.

Without them a side over 1008 gets the stock DETR: 1344x672 AP 0.687 -> 0.576, APs 0.470 -> 0.270, IoU 0.900 -> 0.804, lost 9.5 -> 11.5%, invented 7.1 -> 7.7% (150 images, 16:9 crops). Up to 1008 the removal changes no bit (420, 672, 896x504, 1008x560, 1008; one image). The patches are in the git history (`c7b2630`).

Each fix alone at 420 (window on, against stock 1008):

| | grid | size | IoU | lost | invented | w bias | h bias | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| stock SAM3 | | | 0.764 | 63.5% | 494 | -14.1% | -7.7% | 0.275 | 0.498 |
| window only | | | 0.761 | 61.9% | 473 | -14.3% | -7.6% | 0.279 | 0.475 |
| window + grid | x | | 0.786 | 60.9% | 461 | -13.8% | -6.9% | 0.317 | 0.525 |
| window + size | | x | 0.773 | 53.2% | 288 | -3.2% | -2.4% | 0.359 | 0.647 |
| window + grid + size | x | x | 0.811 | 50.2% | 245 | -4.0% | -2.1% | 0.444 | 0.676 |

The ViT window alone barely changes anything (IoU 0.764 -> 0.761, AP +0.004): it is a speed fix. The size patch carries the bias (-14 -> -3%) and the invented boxes (473 -> 288), +0.080 AP alone; the grid patch moves IoU more (it removes the top-left shift), +0.038 alone and +0.085 on top of size (together +0.165, more than the sum).

**What is left**: a bias on small objects only (420, 1008 width 0-32 / 32-64 / 64-128 px: -20 / -10 / -5%; 700: -7 / -3.5 / -2%) and lost small objects. Not the pixels or the ViT (a 420 image pasted into a grey 1008 canvas has no bias): the DETR encoder and decoder attend over 900 tokens instead of 5184, so no grid constant removes it.

| Tried | Result |
|---|---|
| `pad72`: DETR over the trained 72 x 72 field, small-grid features in a corner, grey-1008 features around | bias gone (width +0.2%), IoU 0.810 -> 0.886, lost 51 -> 37% at 420; head 1.5-3x slower (eager 1 row 61 -> 92 ms, 4 rows 74 -> 226); not shipped, worth it if small objects at low imgsz matter |
| RPB deltas in cells / 72 | overshoots +10% at every size |
| query centre / keys / whole decoder / DETR encoder in the 72 frame | no change, or loses objects (decoder: lost 70%) |
| constant w/h bias on the box head | right at 420, +4.7% at 700, +7.9% at 1008 |

SAM3.1 (multiplex checkpoint) shows the same shrink; not supported. The numbers behind this section's older tables: `box_fix/*.csv`; `box_fix/residual_vs1008.py` compares two detection files.

**Check on SA-Co/Gold** (SAM3's own benchmark, SA-1B subset: 997 images, 13258 image-phrase pairs of which 5590 have no object, mostly 2-4-word phrases; boxes only; `saco/run.py`, `saco/score.py`, eager FP16). Against the GT of annotator a (score >= 0.5, IoU 0.5; cgF1 = 100 x positive micro F1 x pair-level MCC; human = annotator b):

| | F1 | MCC | cgF1 | AP50 | false positive on empty pairs | cgF1 1 / 2 / 3 / 4+ words |
|---|---|---|---|---|---|---|
| stock 1008 | 0.679 | 0.772 | 52.4 | 0.843 | 16.7% | 58.9 / 54.3 / 49.9 / 46.7 |
| 672 `fix = true` | 0.630 | 0.766 | 48.3 | 0.811 | 16.8% | 51.9 / 50.5 / 45.1 / 45.5 |
| 672 stock | 0.572 | 0.767 | 43.8 | 0.773 | 16.8% | 46.8 / 45.5 / 41.1 / 43.1 |
| 336 `fix = true` | 0.406 | 0.703 | 28.5 | 0.644 | 14.1% | 28.9 / 28.1 / 26.9 / 35.2 |
| human (b vs a) | 0.694 | 0.851 | 59.1 | | 8.7% | 64.4 / 61.5 / 55.1 / 53.3 |

Against the 1008 detections (32085 objects >= 0.5): 672 fix IoU 0.871, lost 24.0% (77% of them still there under 0.5), invented 11.8%, w / h bias -3.3 / -2.1%; 672 stock IoU 0.803, lost 29.1%, invented 19.0%, w / h -10.5 / -7.4%, centre -3.7 / -3.2%; 336 fix IoU 0.804, lost 63.6%. Same picture as COCO: the fix removes the bias and the centre shift (+4.4 cgF1 at 672, all from localisation: MCC unchanged), what is left is small objects (672, 1008 width 0-32 px: lost 50%, w -8.7%). Longer phrases cost the 1008 model and people alike; presence (MCC, empty-pair false positives) does not depend on imgsz. Eager timings: ViT 512 / 218 / 74 ms per image at 1008 / 672 / 336, head 41 / 18 / 8 ms per pair. `saco/run_trt.py` runs a `text` engine folder instead (images resized once and cached as uint8 on ext4, ViT batched over images, head over phrase rows, NMS on the GPU): 672 cgF1 48.29 against 48.26 eager, 327 s against 494 s for the 13258 pairs. The other 6 subsets need the MetaCLIP images (Roboflow).

## 3. Masks (`mask_fix/`)

Both fixes shipped; 420 `person` on COCO: mask IoU vs GT 0.545 -> 0.675, area vs GT 0.65 -> 0.87, boxes and scores unchanged.

| Finding | Number |
|---|---|
| no shift in the model: mask centroid vs box, GT and the 1008 mask | within 0.004 of the box (≤ 0.5 px at 420); engine vs eager IoU 0.996 |
| the parser samples the mask bilinearly over the exact box at ceil(cells x 2) (deepstream-ovd); whole cells floor(x1)..ceil(x2) stretched over the box shrink it | area ~0.9 of GT, against 0.64-0.75 |
| the mask head runs the prompt cross-attention, so the wrapper equals transformers' `Sam3Model` (`mask_fix/hf_check.py`) | mask IoU 0.999-1.000 (without it 0.943-0.980), cost < 1% |
| 36 x 36 output vs full-resolution logits | -0.07-0.09 mask IoU, most at 1008 and small objects; a larger mask changes the contract |

Host side of masks in deepstream-ovd (copy to host, parser resample, `nvdsosd`): free at the speeds this GPU reaches. `run_baked.py`, `car_truck` 672 batch 4, 2 cameras, 1120 frames each: interval 0 347.4 s with masks, 345.8 s with `masks = false` (0.5%); interval 4 (24 fps total) 93.0 vs 91.0 s (2%).

**Masks against 1008** (`mask_fix/run.py` + `analyze.py`, eager FP16, 200 images, person/car/dog/cup, masks compared in a 420 frame; `box` = what the deepstream-ovd parser draws, bilinear over the box). The same 478 GT objects found by every run, mask IoU vs GT:

| run | full logits | 36 x 36 output | parser (`box`) |
|---|---|---|---|
| 1008 stock | 0.840 | 0.733 | 0.738 |
| 672 fix | 0.830 | 0.730 | 0.735 |
| 672 stock | 0.830 | 0.732 | 0.733 |
| 336 fix | 0.735 | 0.666 | 0.660 |

Against the 1008 mask of the same detection (1243 pairs at 672 fix): centroid offset 0.000 of the box, area 0.98-0.99, IoU 0.86 (full) / 0.75 (parser; two 36 x 36 grids at different scales disagree on edge cells). At 672 a mask is as good as at 1008 for an object both find; what 672 loses is objects, not mask quality. Nothing left to fix in the mask path; the 36 x 36 output (-0.10 IoU against full logits) is the remaining cost and a contract change.

## 4. Classes: cost and ways to change them at runtime

Only the DETR encoder, decoder and mask head run per class slot; the ViT runs once. TensorRT 420 b1: 1 -> 4 classes +18 ms (~6 ms per class: encoder 3.1 -> 7.0, decoder 11.7 -> 14.1, mask head 1.7 -> 5.0). Batching the slots (rows) is what keeps it at ~6 ms: the head is launch-bound, the weights are read once per layer for all rows.

| Way | Status | Key numbers |
|---|---|---|
| `baked`: classes as constants, slots in the batch axis | shipped (`ovd/1`) | one engine per class set; re-export to change |
| `text` split in three engines: ViT once per image, head per (image, class) row, text encoder | dropped (VRAM) | head 5.7 ms per row + 4 (R = 1 / 4 / 8: 10.0 / 23.4 / 46.0 ms); context ~48 MiB per `max_rows` row (8: 390 MiB); deepstream-ovd 2 cameras 45 fps with masks vs ~29 for the old one-engine text; class change 0.2 s known / 6.6 s new, no stall |
| `text` (`ovd/2`): K plugin slots (plugin `OvdExternalText` v2, `ovd_set_text`), shared text encoder | shipped | a `baked` engine with live classes in stock `nvinfer`: same detections as baked on the same features (bit-identical against an engine from the same build; against a separate build IoU 0.99), same speed (b1 78.1 vs 77.8 ms, b2 141.7 vs 142.1); deepstream-ovd 13.6 vs 13.8 fps, switch ~0.5 s known / ~8 s new; empty slots cost ~6 ms each until 2026-12-23, now see the slot branches below. Generation tag: the class column is `slot + K x (version % 8)`, so labels follow the features each run read: 2 cameras, 61 changes 0.4 s apart that reorder the slots, no wrong label (per-camera counts as in a run without changes) |
| one-engine `text` with 5 fixed slots | dropped | ~100 ms at b1 whatever the use; a class change reloaded the 968 MB engine (11-15 s stall) |
| data-dependent rows: compact slots (`nonzero`/`index_select`), plugin slots sliced to the k in use | dropped | compact: faster only at 1-2 slots, 8-13% slower than baked at 1 (host sync, no CUDA graph, DETR out of Myelin fusion); dynamic k does not build on TensorRT 11.5 ("Could not find any implementation for node {ForeignNode[...Sigmoid]}") |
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

**Slot branches: a run costs the classes in use** (`export.merge_text`, 2026-12-23). One TensorRT `If` per slot size (powers of two below K, and K) after the shared ViT; the graph reads the slots in use from `text_mask` and runs the smallest head that holds them, so the plugin, the outputs and `ovd/2` are unchanged. 672, K = 4, through TensorRT (30 COCO images, `person car dog cup`):

| slots in use | b1 | b4 | the K = 4 engine without branches (b1 / b4) |
|---|---|---|---|
| 1 | 143 ms | 550 ms | 176 / 698 ms (baked `person`: 141 / 550) |
| 2 | 159 | 637 | same |
| 3, 4 | 188 | 744 | 177 / 700 |

- All slots in use cost ~6% more than without branches; engine file +40 MB, context memory 1952 vs 2172 MiB. (The engine without branches is the one before the DETR frame, which adds ~0.5%.)
- Same detections: 131 / 131 `person` boxes against the baked engine (score delta at most 0.018), and every class keeps its count when others are switched on.
- Nested `If`s with a dynamic batch do not build on TensorRT 11.5 (Myelin `proxy_value.cpp: producer is not shape_call`; a fixed batch builds). Side by side, each with a zero branch, and added: builds. The head weights are stored once in the outer graph.

**Plugin slots vs the split** (deepstream-ovd, 672, 2 file cameras, interval 0, cam0 `person`, cam1 `car`, 45 s): split 7.59 fps total, VRAM 3.9 GB (of 4); plugin slots (K = 4, `max_batch` 4) 6.18 fps, 2.6 GB. Switch: known classes ~0.5 s for both, new ones ~6.5 / ~8 s. The plugin engine runs all K slots whatever is in use (here 2 of 4 empty, ~10 ms per empty slot and image), the split only the rows in use; the VRAM decided it.

**Encoded text = baked beyond person** (`tools/compare.py engines`, 672, 300 images, the split engines with the shared text encoder): `car` (from `car, truck`): 97 boxes each, score change of the same object median 0.000, worst -0.044, none gone or new, AP@0.5 0.779 vs 0.768 (95% [-0.008, +0.038]); `dog`: 7 boxes each, worst -0.003. Text encoded at runtime gives the baked detections for any class, not only `person`.

**Compound prompts select** (`compound/run.py`, 672, 313 COCO images with a person and a bicycle, dog or phone, 741 people; a person is positive from the labels: a bicycle under them, a dog next to them, a phone in their box). ROC AUC of the prompt's score between positive and negative people, share over 0.5:

| prompt | AUC | positives > 0.5 | negatives > 0.5 |
|---|---|---|---|
| `person` (baseline; bicycle / dog / phone) | 0.52 / 0.66 / 0.77 | 95-100% | 94-95% |
| `person riding a bicycle` | 0.980 | 66% | 1.2% |
| `cyclist` | 0.973 | 71% | 2.1% |
| `person walking a dog` | 0.962 | 81% | 5.6% |
| `person using a phone` | 0.889 | 59% | 2.5% |
| `person on the phone` | 0.914 | 88% | 21% |
| `dog walker` | 0.750 | 0% | 0% (scores ~0) |

A relation phrase picks the right people rather than every person, at the cost of recall (59-81% of the positives at 0.5; lower the threshold for such prompts). Compound nouns the model does not know (`dog walker`) find nothing.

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
  - **Mean instead of zero** for a cut block (the constant with the least squared error; mean output per channel over 64 other images), dropped 2026-12-23. 672, 150 crops 16:9, 4 classes, both ranked on 24 other images; AP / lost against the unpruned model (0.677): 6 blocks 0.676 / 2.7% vs zero 0.669 / 3.8%; 12: 0.663 / 4.7% vs 0.669 / 4.6%; 18: 0.649 / 8.3% vs 0.626 / 12.0%; 24: 0.581 / 16.1% vs 0.556 / 22.2%. It only helps where the model is already too damaged to ship; at 6-12 blocks the two are level, and so are single cuts (median disturbance 0.018 both). The mean is 25-60% of the output energy of most late blocks (94% in the last MLP), but the layers after it do not need it.
- Worth trying: the ViT is the bill: a smaller imgsz, pruning, a distilled or INT8 ViT (INT8 is outside the FP16 rule: the user decides).

## 7. Export and precision

- FP16 strongly typed: the ONNX dtype is the engine precision (`onnx_to_fp16`, no shape inference: it needs ~7 GB RAM). An engine loads only in the TensorRT version that built it; the ONNX travels.
- **`pixel_values` stays fp32**: `nvinfer` only writes float32 images; an fp16 input ran with no error and no detections. Run an I/O type change through its real consumer.
- BF16 dropped: `ConvTranspose` has no BF16 kernel, the build that worked gave NaN, and it was 26% slower. FP32 only as a rare reference; never `torch.autocast` over FP32 weights (8 s vs 0.2 s per forward on 4 GB).
- `weight/timing.cache` cuts a ViT build from 110 to 42 s; `HF_HUB_OFFLINE=1` cuts model load from 20-36 min to 15 s.
- **Baked export without a build** (`refit.py`): the template ONNX (class text as graph inputs, cached per size and class count) gives one shell engine per template, batch profile, `trt_args`, TensorRT and GPU, built with `REFIT_INDIVIDUAL` and only `text_features` / `text_mask` refittable; every class set after that is a refit of those two weights. A shell built with `person` (3 tokens) and refit to `person`, `car` and the prompt-free `object` (8 tokens): every detection identical to an engine built for that class (835 / 97 / 1178 boxes, score change 0, `tools/compare.py`, 300 images), the same speed (672 b1 137.8 vs 138.2 ms, b4 543.1 vs 543.5). Time per new class set, `export.py` end to end at 672 into `weight/`: 44-67 s against 2-5 min for a `trtexec` build (the shell build itself 109-130 s once). Where it goes: Python imports (torch, transformers) 10-12 s, model load 2-9 s and the first text encode ~4 s (page cache), ONNX copy 9-13 s in parallel with the refit; the refit itself is 0.1 s, but `refit.py` spends ~7 s in `serialize()` and ~7 s writing 1 GB, 10-26 s in all depending on WSL I/O. That is the floor without a resident process: a refitted plan differs from the shell in ~220 KB spread over 4.4 MB (TensorRT folds text-derived constants), so it cannot be patched in place, and the per-folder ONNX cannot share the template's weights through a hard link or symlink (`onnx.load` refuses external data with several links or a symlink).

## 8. Input resize

SAM3 was trained on antialiased resizing; plain bilinear drops source pixels when a large frame shrinks. 250 SA-1B images (2250 x 1500) at 672, before the frame, against 1008: bilinear lost 25.1%, area 24.5%, antialiased 24.3% (95% of the last minus bilinear [-1.2, -0.2]), cgF1 46.97 / 47.15 / 47.63, invented unchanged; at 1008 no gain. deepstream-ovd uses `scaling-filter=3` (GPU-Super). COCO cannot show this: its images are smaller than the input.

**Stretch or letterbox** (2026-12-22; 150 images, 16:9 crops; lost and invented against stock 1008 on the stretched image, which favours stretching, AP on COCO labels does not):

| | image inside the input | AP | APs | lost | invented |
|---|---|---|---|---|---|
| **672 stretched** | 672x672 | 0.676 | 0.438 | 16.2% | 5.7% |
| 672, squeezed to 4:3 then padded | 672x504 | 0.676 | 0.400 | 18.6% | 5.6% |
| 672 letterbox, grey / black | 672x378 | 0.656 / 0.663 | 0.375 / 0.382 | 22.2 / 21.1% | 5.0 / 4.4% |
| 1008 stretched | 1008x1008 | 0.706 | 0.510 | | |
| 1008 letterbox, grey | 1008x567 | 0.692 | 0.476 | 8.9% | 6.5% |
| 1008x560 input, no padding in the ViT | 1008x560 | 0.682 | 0.423 | 12.5% | 4.0% |

A letterbox costs the full ViT time for fewer patches on the image. Keeping the aspect pays only as a non-square input.

**What a small input loses** (672 against stock 1008, same set, size = sqrt(area) as a share of the frame; 3% = 43 px at 1080p): lost 53% under 3%, 22% at 3-6%, 18% at 6-12%, 2% above. Of the 168 lost, the 1008 score is 0.58 at the median and 0.8 or more for 1%; 68% are still there at 0.3-0.5; 53% lie in COCO crowd regions, 14% match a label. COCO labels found at 1008 / 672: under 3% 45 / 37%, 3-6% 82 / 74%, 6-12% 83 / 83%, above 96 / 97%.

**Score threshold against 1008 at 0.5** (same set; chosen and scored on the same 150 images, a starting point for a pipeline setting, not part of `fix`). The threshold that gives about as many boxes without a COCO label outside crowds as 1008 (155), and the COCO labels found there (1008: 84.4%):

| | 336 | 420 | 672 | 1008x560 | 952 |
|---|---|---|---|---|---|
| threshold | ~0.37 | 0.40 | 0.425 | ~0.44 | 0.475 |
| labels found | ~72% | 77.7% | 84.2% | ~85% | 84.9% |
| labels found / boxes without a label at 0.5 | 67.9% / 82 | 75.1% / 96 | 82.4% / 122 | 83.1% / 123 | 83.9% / 142 |
| median score change, size under 3 / 3-6 / 6-12 / over 12% | -0.37 / -0.33 / -0.22 / -0.07 | -0.31 / -0.18 / -0.11 / -0.05 | -0.12 / -0.05 / -0.04 / -0.02 | -0.10 / -0.05 / -0.02 / -0.02 | -0.05 / -0.02 / -0.01 / 0.00 |

No threshold makes 336 or 420 match 1008: at 0.15 336 finds 81.0% with 856 boxes without a label.

## 9. Open

The slot count K of a `text` engine is still an export choice (a larger K costs only when used, plus one branch in the engine file); K = 8 is not measured.
