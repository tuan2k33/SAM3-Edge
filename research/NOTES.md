# Notes

What was tried, what was measured and why things are the way they are: the one research record of this repo. Each section opens with its verdict. Usage is in the [README](../README.md); the experiments that back a shipped decision live next to this file (`box_fix/`, `window/`, `prune/`, `mask_fix/`, `profile/`, and the parked `prompt_free/`), the tools that are reused in `tools/`. Directions that were dropped are summarised in section 8; their scripts were removed and come back with `git show 216c018:<path>`. On 2026-12-20 the raw per-run result files (JSON, logs, per-image rows) were consolidated into CSV files in their folder (`window/patch_size.csv` + `patch_size_rows.npz`, `window/engines.csv`, `window/bench.csv`, `prune/engines.csv`, `prune/bench.csv`; the originals: `git show 4ee50ab:<path>`).

Engine and mode names before 2026-12-20: `set-classes` = `baked`, `open-text` = `text` (also in the result CSVs). Dev machine for the numbers below unless noted: RTX 3050 Ti 4 GB, WSL2 Ubuntu 26.04, TensorRT 11.4, Python 3.14.

## 1. TensorRT 10 vs 11, and the fp32 image input

**Verdict: shipped.** FP16 ONNX built strongly typed, the image input stays fp32; the ONNX is what travels between TensorRT versions.


- An `.engine` only loads in the TensorRT major version that built it. The `.onnx` is what travels.
- TensorRT 11 is strongly typed: there is no `--fp16`, the dtype of each tensor in the ONNX is the precision of the engine. So `export.py` converts the graph to FP16 (`onnx_to_fp16`). TensorRT 10 defaults to weak typing and needs `--stronglyTyped` for the same result; `run_trtexec` always passes it (a no-op on 11).
- **The image input must stay fp32.** After the move to an FP16 ONNX, `pixel_values` was fp16 too. Python callers did not care, but `nvinfer` only writes float32 images: the pipeline ran with no error and no detections. How it was found: the engine alone gave the right boxes on `bus.jpg`, so the engine was fine; the `nvinfer` log showed `INPUT kHALF pixel_values`; an engine with an fp32 input and a `Cast` behind it gave 7 people per frame. `onnx_to_fp16` now keeps `pixel_values` fp32. `text_features` (open-text) stays fp16 because the plugin copies those bytes itself.
- Lesson: a change of an engine's I/O types has to be run through its real consumer. The README of 2026-11-10 said "not run here: the DeepStream pipelines", and that is where the bug was.

## 2. BF16 instead of FP16: no

**Verdict: dropped.** BF16 engines gave NaN everywhere and were 26% slower even before that; FP16 does not overflow on this model. Probe script removed.


| | sign | exponent | mantissa | range |
|---|---|---|---|---|
| FP32 | 1 | 8 | 23 | ~3.4e38 |
| FP16 | 1 | 5 | 10 | 65504 |
| BF16 | 1 | 8 | 7 | ~3.4e38 |

BF16 is FP32 without its low 16 bits: no overflow, but 3 fewer mantissa bits than FP16. (TF32 is different: a compute mode inside the tensor cores, the data stays FP32.)

A probe (`research/bf16_probe.py`, removed; `git show 216c018:research/bf16_probe.py`) ran `export.py` with a BF16 converter (fp16 in and out, BF16 inside). On TensorRT 11.4: the first build failed because `ConvTranspose` has no BF16 implementation (kept as an fp16 island between two `Cast`s); the second built, and every output was NaN (every reference box lost). A guess that the `-FLT_MAX` attention-mask fill rounded to `-inf` was wrong (no such constant in the graph). Not root-caused: the next step would be to mark intermediate outputs and find the first NaN layer.

| GPU compute time | batch 1 | batch 4 |
|---|---|---|
| FP16 | 84 ms | 318 ms |
| BF16 | 106 ms | 394 ms |

Even with the NaN fixed BF16 is 26% slower here, and FP16 does not overflow. Worth another look only for a model that overflows in FP16.

Precision rules that stand:

Always run and test in FP16 — TensorRT engines and PyTorch tests/benchmarks alike (`model.half()`, pixel scaling kept in fp32). Never use FP32, and never `torch.autocast` over FP32 weights: FP32 is only marginally more accurate and much slower, and on the 4 GB dev GPU (RTX 3050 Ti, sm_86) autocast keeps both weight copies and spills out of VRAM (8 s/forward vs 0.2 s for a real fp16 model). Do not spend time on FP32 comparisons. FP8 needs sm_89+ and cannot be built or run here.

TensorRT 11 is strongly typed: `trtexec` has no `--fp16`, the engine precision is the dtype in the ONNX (TensorRT 10 needs `--stronglyTyped` for the same behaviour; `run_trtexec` always passes it, a no-op on 11). `export.py` exports the FP32 graph (sdpa) and converts it with `onnx_to_fp16` (onnxconverter-common; outputs and text inputs become fp16 too, `pixel_values` stays fp32 with a `Cast` behind it because `nvinfer` only writes float32 images; no shape inference because it needs ~7 GB RAM, so leftover `Cast(to=fp32)` nodes are patched there), for the `set-classes` engine and for both `open-text` engines (`sam3open_text.py` and the plugin read fp16 text features). Engine `person` @420: 100/106 boxes, IoU 0.829, ~76 ms/frame, same accuracy as the old `--fp16` engines. Exporting a `.half()` model with `attn_implementation="eager"` also works (~69 ms) but sdpa's ONNX symbolic breaks an fp16 graph (fp32 mask constants).

`run_trtexec` passes `--timingCacheFile=weight/timing.cache` (unless `trt_args` in the export config sets its own): a rebuild reuses the tactics timed before (the ViT part of a build went 110 s -> 42 s), delete the file after a TensorRT or driver change.

Set `HF_HUB_OFFLINE=1` when exporting from the local HF cache: the `[Load]` step drops from 20-36 min to ~15 s. The machine has 7 GB RAM; the export process can be OOM-killed while `trtexec` runs (the child keeps going, check `sam3.engine`).

## 3. Object queries (200 per class slot) are not worth cutting

**Verdict: dropped.** Fewer queries lose detections and save no time; there is no `--num-queries`.


The 200 learned object queries (`Sam3DetrDecoder.query_embed`, paper default `Q=200`) cannot be shrunk cheaply: truncating to the first N (tried 100/50/25 on 24 frames of `pedestrians.mp4`, imgsz 420, Q=200 as reference, conf 0.3 + NMS 0.6) kept ~83-90% / 68-82% / ~59% of the reference detections with growing score drift, and the PyTorch fp32 forward time did not change measurably (~420 ms; backbone + DETR encoder dominate). Only 85 of 200 queries ever fired on that clip but which ones depends on the image (query 87 alone took 22/236 detections), so there is no fixed "best N". Each query is conditioned on one prompt, so a shared pool across classes is not possible either; cost scales with the number of classes/slots. There is deliberately no `--num-queries` option.

## 4. Prompt-free: learned prompt and point grid

**Verdict (2026-12-21): a learned class-agnostic prompt works and fits `ovd/1` as it is.** It is a plain `baked` engine with one class slot, `classes = object@output/prompt_free_learned/all_t8.pt`: 8 trained text tokens, the whole model frozen. On COCO val2017 (500 images, never trained on) it finds as many objects in its top 100 as the 80 true class names run in 16 passes of 5 slots (box R@0.5 (top 100) 0.751 against 0.745, mask 0.619 against 0.618). It runs at the speed of baked `person` (78.6 against 78.9 ms at batch 1 on the same hot, shared GPU), and the engine gives the same numbers as eager. It needs no host post-process. Trained on the 20 VOC classes only, it keeps the 60 other classes at R@0.5 (top 100) 0.668: above the word "object" (0.634), below their true names (0.732). So it generalises beyond its training classes instead of turning into a COCO detector, though it is best on what it saw. Where it falls short is the score: at a fixed threshold it keeps fewer objects than the 80 names (recall 0.55 against 0.67 at score >= 0.3, AP@0.5 0.474 against 0.582). Use a threshold of about 0.1-0.2 with it. Whether prompt-free comes back on the contract is the user's call (it was parked on 2026-12-20). The point grid below stays parked: lower recall, 122 ms and a host post-process.

**Against other class-agnostic detectors** (`research/objectness/README.md`, same 500 images, IoU-averaged AR@100): OWLv2 B/16 objectness at 960 finds more and boxes tighter (unseen R@0.5 0.87, AR@100 0.62, 47 ms as a TensorRT engine, no masks) than this prompt (`voc_t8` unseen R@0.5 0.67, AR@100 0.43); the prompt ranks better (AP@0.5 0.47 vs 0.39) and gives masks. For "every object, boxes only", OWLv2 is the better base.

### Learned prompt (2026-12-21)

`prompt_free/learn_prompt.py` does the whole thing: `gt` (a COCO train2017 sample), `cache`, `train`, `eval` (eager or a baked engine), `curve`. The method:
- **Features are computed once.** The ViT + FPN level-2 features of 6000 random train2017 images were cached at 420 with `fix = true`: 2.8 GB fp16, 53 s per 500 images.
- **Only the prompt is optimised.** It is the text features of one class slot, `[T,256]` with its mask padded to 32 tokens like a real prompt, initialised from the encoded word "object". Gradients go through the frozen FP16 DETR encoder, decoder and heads only; the master copy of the prompt is fp32, with loss scaling.
- **The loss is DETR's**: a Hungarian match on class-less GT (cost 2 focal + 5 L1 + 2 GIoU), then sigmoid focal (alpha 0.25, gamma 2) on the 200 query logits plus L1 and GIoU on the matched boxes, plus BCE on the presence logit. Crowd regions are ignored. AdamW at lr 3e-3 with cosine decay, batch 8, 3 epochs: 9 min for 4632 images. The last 300 cached images are the dev split.
- **Splits** follow the open-world protocol of `research/objectness/`. `voc_*` prompts train only on instances of the 20 VOC classes, on the images that have one; other objects are left unlabelled, as in OLN. `all_*` prompts train on all 80 classes.
- **Two traps.** The reference box of the last decoder layer must be detached, and the inverse sigmoid computed in fp32: `log(x / (1 - x))` with `1 - x` clamped at 1e-3 overflows fp16 in backward, and every step goes NaN. Unpadded (T-token) and 32-padded prompts give different outputs (box 0.14, logit 0.13 max difference), so the prompt is trained padded, which is the form the engine and `text` mode use.

Evaluation: the first 500 images of val2017 by id (3504 instances, crowd ignored), 420, FP16, the masks are the contract's 36 x 36 ones. Every method goes through class-less box NMS 0.7 and keeps its top 100 by score. R@0.5 (top 100) counts the objects matched at IoU >= 0.5 by any of the 100 detections. AP@0.5 uses one-to-one greedy matching. Seen = the 20 VOC classes (2047 instances), unseen = the other 60 (1457). Detections are written as COCO json, `output/prompt_free_learned/dets_<prompt>_420_n500.json` (category 1, xywh in original pixels), for `research/objectness/` to score with its own script.

| prompt (slots x passes) | box R@0.5 (top 100) all / VOC / non-VOC | box AP@0.5 all / VOC / non-VOC | mask R@0.5 (top 100) all / VOC / non-VOC | box recall at score >= 0.3, dets per image |
|---|---|---|---|---|
| word `object` (1) | 0.485 / 0.378 / 0.634 | 0.043 / 0.011 / 0.044 | 0.341 / 0.217 / 0.515 | 0.035, 1.2 |
| word `thing` (1) | 0.563 / 0.492 / 0.663 | 0.066 / 0.018 / 0.074 | 0.356 / 0.251 / 0.505 | 0.016, 0.3 |
| learned `voc_t3` (1, 3 tokens, VOC) | 0.737 / 0.775 / 0.683 | 0.422 / 0.414 / 0.207 | 0.600 / 0.624 / 0.567 | 0.417, 5.0 |
| **learned `voc_t8`** (1, 8 tokens, VOC) | 0.731 / 0.776 / **0.668** | 0.472 / 0.510 / 0.210 | 0.607 / 0.632 / 0.572 | 0.440, 4.9 |
| learned `voc_t32` (1, 32 tokens, VOC) | 0.727 / 0.759 / 0.683 | 0.403 / 0.368 / 0.229 | 0.609 / 0.627 / 0.583 | 0.442, 5.9 |
| words `person`, `animal`, `vehicle`, `object` (4 x 1) | 0.646 / 0.707 / 0.561 | 0.356 / 0.496 / 0.064 | 0.525 / 0.575 / 0.453 | 0.379, 7.4 |
| learned `voc_s4_t8` (4 x 1, 8 tokens each, from those 4 words, VOC, 2 epochs) | 0.681 / 0.735 / 0.605 | 0.410 / 0.510 / 0.118 | 0.565 / 0.605 / 0.509 | 0.435, 7.7 |
| **learned `all_t8`** (1, 8 tokens, all 80) | **0.751** / 0.780 / 0.711 | 0.475 / 0.418 / 0.344 | **0.619** / 0.637 / 0.594 | 0.550, 7.9 |
| `all_t8` as the TensorRT engine `sam3_420_baked_object` | 0.751 / 0.780 / 0.712 | 0.474 / 0.418 / 0.342 | 0.619 / 0.635 / 0.596 | 0.552, 7.9 |
| upper bound: the 80 true names (5 x 16) | 0.745 / 0.755 / 0.732 | 0.582 / 0.559 / 0.474 | 0.618 / 0.632 / 0.599 | 0.671, 14.8 |

By object size (box R@0.5 (top 100), `all_t8` / 80 names): small (< 1% of the frame) 0.584 / 0.573, medium 0.973 / 0.974, large 0.993 / 0.993. Small objects are what is missed, as at every 420 setting (section 5).

Box recall against the score threshold (`learn_prompt.py curve`). "On an object" is the share of detections that hit a labelled COCO object, a lower bound on precision because unlabelled objects count as wrong:

| threshold | `voc_t8` dets/img, recall all / non-VOC, on an object | `all_t8` | 80 names |
|---|---|---|---|
| 0.05 | 71, 0.728 / 0.664, 0.14 | 83, 0.750 / 0.709, 0.12 | 71, 0.743 / 0.728, 0.12 |
| 0.1 | 33, 0.689 / 0.607, 0.22 | 47, 0.734 / 0.692, 0.17 | 51, 0.736 / 0.716, 0.15 |
| 0.2 | 9.4, 0.564 / 0.450, 0.46 | 15, 0.646 / 0.596, 0.35 | 27, 0.711 / 0.682, 0.23 |
| 0.3 | 4.9, 0.440 / 0.305, 0.63 | 7.9, 0.550 / 0.515, 0.51 | 15, 0.671 / 0.637, 0.36 |
| 0.5 | 1.7, 0.212 / 0.104, 0.84 | 2.8, 0.303 / 0.302, 0.73 | 7.3, 0.606 / 0.574, 0.59 |

- **Against the point grid** (below; first 200 images, masks at 120 x 120, up to 675 raw masks): mask recall 0.62 raw, 0.48 after the host post-process with 52 masks per image. `all_t8` on the same 200 images: mask 0.637 and box 0.763 at 36 x 36 with at most 100 detections, from a contract engine, at 79 against 122 ms.
- **Against the words**: a learned prompt turns `object` (AR 0.49, AP 0.04, almost nothing over score 0.3) into a working detector. The words find unseen classes but not people: VOC recall 0.38 for `object`.
- **One slot beats four.** Four slots trained jointly (one Hungarian match over all 800 queries, initialised from `person`, `animal`, `vehicle`, `object`) are worse except on VOC at a fixed threshold: R@0.5 (top 100) 0.681 against 0.731, non-VOC 0.605 against 0.668, AP@0.5 0.410 against 0.472. They also cost about 18 ms more (3 extra slots, section 10). The word initialisations pull the slots toward their words, and duplicates across slots compete for the top 100.
- **Tokens**: 8 is the best of 3 / 8 / 32 on AP. 32 tokens learn slower (dev AR 0.669 after epoch 1 against 0.729 for 8).
- **More epochs did not help.** Dev R@0.5 (top 100) for `voc_t8` was 0.729 / 0.727 / 0.725 after epochs 1 / 2 / 3, with non-VOC 0.654 -> 0.638: longer VOC training slowly trades unseen recall for seen.
- **Engine check.** Built with the default `trt_args` (73 s from the timing cache); its manifest is the usual `baked` one with `labels: ["object"]`. `tools/bench_slots.py`, same session, another program on the GPU: `sam3_420_baked_object` 78.6 ms at batch 1, 228.4 ms at batch 4; `sam3_420_baked_person` 78.9 and 221.9 ms. The 61 ms of section 10 was a cooler, quieter GPU.
- **How it ships**: `classes = <label>@<path to .pt>` in `[export]`, one entry per slot (slot 0 of the file). It can be mixed with words (`classes = person, object@...pt`); the folder and the manifest use the label. The default behaviour is unchanged. The `.pt` (`text_features [K,32,256]`, `text_mask [K,32]`) is also exactly what the `text` engine takes at runtime, so a `text` engine could run it with no export at all (not tried).
- **Not tried yet**: aux losses on the 5 earlier decoder layers, flip augmentation or more images (6000 cached; train2017 has 118k), a calibration term for the scores, other datasets for classes outside COCO (LVIS, Objects365; not local), imgsz 588 for small objects.

### Point grid through the tracker (2026-11)

**Parked (2026-12-20, the user's call).** It worked as measured below (all 3 masks per point at the decoder's resolution, COCO recall 0.62 raw at 420, 122 ms) but needs a host post-process that no pipeline runs, so it left `export.py` and the engine contract. The code is `research/prompt_free/`: `export_prompt_free.py` (the wrapper, imports `export.py`'s shared pieces), `infer_prompt_free.py` (one image + `postprocess`), `eval_prompt_free.py` (COCO recall). Generic text prompts for the detector were dropped (recall 0.21-0.42; remeasured above with the learned-prompt metric).


The engine output is raw: post-process it on the host (`prompt_free/infer_prompt_free.py: postprocess`: drop masks under `--min-area`, NMS by mask IoU 0.5 with the largest mask first, drop masks >= 90% inside a kept one, optional `--max-area`). Do not filter on score: the predicted IoU ranks parts above whole objects (person recall 0.60 -> 0.07 at score >= 0.7) and the object score is always >> 0 (no memory).

Recall = share of COCO val2017 ground-truth instances (first 200 images, 1444 instances) with a mask of IoU >= 0.5, class-less (`prompt_free/eval_prompt_free.py` for an engine, `research/prompt_free_levers.py`, removed, `git show 216c018:research/prompt_free_levers.py`, for the same wrapper in eager PyTorch). "Raw" is before the post-process, "post" after it.

| imgsz | points | masks kept per point | mask size | min area | raw | post | masks per image | person raw / post | small (<1% of frame) raw / post |
|---|---|---|---|---|---|---|---|---|---|
| 420 | 225 | best | 36 | 0.3% | 0.35 | 0.32 | 27 | 0.21 / 0.18 | 0.16 / 0.13 |
| 420 | 225 | best | 120 | 0.3% | 0.44 | 0.36 | 29 | 0.30 / 0.22 | 0.29 / 0.17 |
| 420 | 225 | all 3 | 36 | 0.3% | 0.51 | 0.43 | 45 | 0.47 / 0.43 | 0.27 / 0.19 |
| **420** | **225** | **all 3** | **120** | 0.3% | **0.62** | 0.48 | 52 | 0.60 / 0.50 | 0.44 / 0.23 |
| 420 | 225 | all 3 | 120 | 0.05% | 0.62 | 0.57 | 72 | 0.60 / 0.57 | 0.44 / 0.38 |
| 700 | 256 (stride 3) | all 3 | 200 | 0.05% | 0.74 | 0.63 | 58 | 0.77 / 0.70 | 0.56 / 0.43 |

- **The engine since 2026-11-12: all 3 masks per point at the decoder's own resolution** (bold row; `imgsz / 14 * 4` = 120 at 420, so N = 675 masks). The first engine kept the best of the 3 masks at 36x36: recall 0.35. Same latency (122 ms at batch 1, the mask decoder computes the 3 masks anyway); the engine row and the eager row agree. The 3 masks of a point are part / object / whole, and the predicted IoU picks the part too often.
- The post-process default `--min-area 0.003` costs most of the small objects; 0.0005 gives 0.57 with 72 masks per image. It is a trade of recall against the number of masks; the default was left alone.
- imgsz helps more than anything else at equal point count (700 with 256 points beats 420 with 225 points everywhere), and it is what fixes the IoU >= 0.7 numbers (raw 0.61 vs 0.37). A 700 engine is not built: the eager wrapper ran out of memory on the 4 GB GPU with 625 points (stride 2), 256 points fit.
- A denser grid at 420 (900 points) reached 0.72 raw in an earlier run (before the fix below), with 2700 masks to post-process; not pursued.
- **A bug in the evaluation, fixed 2026-11-12:** the mask IoU was summed in fp16, which overflows above 65504 pixels (a mask over 37% of a 420 frame), so large objects counted as missed. Numbers quoted before that date are too low (the first engine was reported as 0.31 raw / 0.27 post; it is 0.35 / 0.32, and large objects 0.71, not ~0.4).
- Size filters alone do not remove the background (hundreds of mid-size patches); dropping masks >30% of the frame removes whole large objects and leaves their fragments. On a static camera (`pedestrians.mp4`) keeping only masks that overlap motion (median background) leaves ~7 masks per frame instead of ~110, but then plain background subtraction does most of the job.

`research/generic_prompts.py` (removed, `git show 216c018:research/generic_prompts.py`) showed that class-agnostic text prompts ("object", "thing", ...) do not work with the detector (best: recall 0.21-0.42 vs 0.90 when the prompt is the true class names, `generic_prompts.log`), which is why prompt-free uses the tracker.

### Probe: is the learned prompt a word, and can real embeddings do the same without training (2026-12-21)

**Verdict: no real word, and no training-free combination of real embeddings, gets there.** The learned prompt's nearest neighbour among 32,307 candidates (COCO names, ~560 everyday nouns, generic words and phrases, all CLIP-vocabulary words) is the word `object` (rank 1 of both cosine and token-match; cosine 0.92 to `all_t8`), then `an object`, `some object`, `objects`, `item`, `thing`; `everything` ranks about 12,000. That proximity is partly by construction (training starts from the `object` tokens), and it is no use: `object` scores 0.483 against 0.752. A small move in the post-text-encoder space is what the 8 trained tokens buy, and no word lives there. The best training-free constructions reach 0.66-0.71 recall; the learned prompt also has the score calibration (AP@0.5 0.47 against 0.04-0.10 for every real-embedding prompt), which no construction gets. Averaging VOC names only gives `voc20/pooled_x1` 0.710 / 0.731 / 0.682 (all / VOC / non-VOC), against `voc_t8` 0.731 / 0.775 / 0.669: on the 60 unseen classes it is even slightly above the trained prompt in recall, but not in AP (0.051 against 0.210) and not on the seen ones.

Script `prompt_free/probe_prompt.py` (`prep`, `eval`; word lists in `probe_vocab.py`), results in `output/prompt_free_learned/probe/` (`nearest.json`, `dev.json`, `eval.json`, `eval_picks.json`). Same protocol as above (500 val2017 images, 420, class-less NMS 0.7, top 100, box recall at IoU 0.5), run through the decoder on cached ViT features, which reproduces the earlier numbers to 0.002. 92 constructions were first scored by recall on a dev split (the last 300 cached train2017 images, held out of both learned prompts), then the best of each family and all the baselines on the eval 500. Built from lists of names: `c80` the 80 COCO names, `voc20` the 20 VOC names, `obj` 559 everyday object nouns (furniture, tools, food, animals, vehicles, devices; no sky/wall/road).

| prompt | R@0.5 all / VOC / non-VOC | AP@0.5 all / VOC / non-VOC | dev R all |
|---|---|---|---|
| word `object` | 0.483 / 0.376 / 0.634 | 0.043 / 0.011 / 0.044 | 0.491 |
| word `thing` | 0.563 / 0.490 / 0.665 | 0.067 / 0.018 / 0.075 | 0.570 |
| words `objects` / `an object` / `some object` | 0.556 / 0.476 / 0.668, 0.543 / 0.447 / 0.677, 0.555 / 0.465 / 0.682 | 0.040, 0.076, 0.099 (all) | 0.555, 0.552, 0.563 |
| **learned `all_t8`** | **0.752** / 0.781 / 0.711 | 0.475 / 0.419 / 0.344 | 0.761 |
| **learned `voc_t8`** | 0.731 / 0.775 / 0.669 | 0.472 / 0.509 / 0.210 | 0.739 |
| 80 true names, 5 slots x 16 passes (earlier) | 0.745 / 0.755 / 0.732 | n/a | n/a |
| `voc20` pooled (mean of all valid tokens of 20 names, one token) | 0.710 / 0.731 / 0.682 | 0.101 / 0.060 / 0.051 | 0.719 |
| `voc20` mean_pad (mean over padded features, mask = union) | 0.692 / 0.726 / 0.644 | 0.077 / 0.064 / 0.023 | 0.699 |
| `voc20` minus 0.25 x mean(sky, wall, floor, road, grass, background, ...) | 0.694 / 0.723 / 0.654 | 0.081 / 0.061 / 0.029 | 0.693 |
| `voc20` `object` + 1.5 (mean - `object`) | 0.685 / 0.729 / 0.623 | 0.085 / 0.075 / 0.024 | 0.681 |
| `voc20` 8 names x 4 tokens in one slot | 0.673 / 0.702 / 0.632 | 0.092 / 0.093 / 0.019 | 0.687 |
| `voc20` one long prompt "person. bicycle. car. ..." (32 tokens) | 0.689 / 0.710 / 0.660 | 0.094 / 0.060 / 0.048 | 0.708 |
| `c80` pooled | 0.678 / 0.671 / 0.687 | 0.086 / 0.040 / 0.058 | 0.693 |
| `c80` mean_pad | 0.660 / 0.646 / 0.680 | 0.087 / 0.049 / 0.046 | 0.661 |
| `c80` 32 name tokens concatenated | 0.664 / 0.655 / 0.678 | 0.070 / 0.030 / 0.052 | 0.676 |
| `c80` frequency-weighted mean | 0.622 / 0.626 / 0.618 | 0.049 / 0.032 / 0.021 | 0.621 |
| `c80` one long prompt (truncated to 32 tokens) | 0.602 / 0.566 / 0.651 | 0.039 / 0.019 / 0.027 | 0.612 |
| `c80` `object` + 4 sd along PC1 of the names | 0.604 / 0.554 / 0.674 | 0.066 / 0.023 / 0.059 | 0.610 |
| `obj` (559 nouns) pooled | 0.661 / 0.640 / 0.691 | 0.081 / 0.035 / 0.059 | 0.672 |
| `obj` mean over valid tokens | 0.669 / 0.669 / 0.668 | 0.084 / 0.053 / 0.037 | 0.671 |

What the constructions showed (dev recall, all):
- **Pooling to one token beats everything else** (0.72 `voc20`, 0.69 `c80`, 0.67 `obj`): repeating the pooled vector 1, 3 or 8 times is identical (attention over equal tokens). Mean over padded features (the token positions are not aligned across names, so the mean blurs BOS/EOS and first words) and mean over valid tokens only come after it (0.70 / 0.68 `voc20`); per-token L2 normalisation hurts (0.65 / 0.56 / 0.58).
- **More classes does not help**: 20 names > 80 names > 559 nouns in all-recall, and 80 names / 559 nouns are better on non-VOC (0.69) than on VOC (0.67-0.70). The VOC-only mean keeps non-VOC at 0.682 (above `object` 0.634, level with `voc_t8` 0.669), so averaging real names generalises as far as the trained prompt does in recall.
- **Token concatenation** (8 x 4, 16 x 2, 32 content tokens in one slot) depends on which names are drawn (three seeds: 0.60-0.69) and is never above the pooled mean.
- **Arithmetic**: `object` + a (mean - `object`) peaks at a = 1 (the mean itself) and falls off beyond (a = 3: 0.31-0.58); subtracting stuff words (sky, wall, floor, ...) never helps by more than noise (0.69 at b = 0.25, falling to 0.50-0.67 at b = 1); adding the first principal direction of the name embeddings to `object` helps only a little over `object` itself (0.60 at 4 sd, 0.41-0.54 below that) and stays far under the mean. Frequency weighting (0.62) is worse than the flat mean (0.66).
- Every real-embedding prompt has the word prompts' score problem: AP@0.5 0.04-0.10, the pooled prompts keep no detection at all at score >= 0.3 (0.0 dets per image; `all_t8` 7.9, `voc_t8` 4.9), so they need a very low threshold and a host that keeps 100 boxes per image; only training moves the scores (AP 0.47). If a training-free general prompt is wanted, use the one-token mean of the VOC (or any ~20 everyday) names, with a low score threshold; for the trained prompt's recall and scores, train.

### One slot + query classification (2026-12-21)

**Verdict: no.** One `all_t8` slot cannot be turned into an 80-class detector by scoring its decoder queries against the class names, and neither can one slot holding all 80 names. `research/prompt_free/classify_queries.py`, COCO val2017 first 500 images, imgsz 420, fix = true, FP16, per class pycocotools AP (mean over the 80 classes; top 300 (query, class) pairs per image, NMS 0.7 per class, top 100).

| | slots | mAP | AP@0.5 | person | car | truck | bus | dog | cat |
|---|---|---|---|---|---|---|---|---|---|
| (a) 80 class names, one slot each | 80 | 0.384 | 0.591 | 0.398 / 0.655 | 0.251 / 0.470 | 0.300 / 0.551 | 0.570 / 0.828 | 0.819 / 1.000 | 0.892 / 0.988 |
| (b) `all_t8`, sigmoid(class logit) | 1 | 0.008 | 0.009 | 0.031 / 0.050 | 0.003 / 0.005 | 0.003 / 0.003 | 0.008 / 0.009 | 0.030 / 0.039 | 0.013 / 0.015 |
| (b) objectness x softmax over classes | 1 | 0.009 | 0.011 | 0.035 / 0.059 | 0.004 / 0.005 | 0.003 / 0.003 | 0.007 / 0.008 | 0.037 / 0.049 | 0.010 / 0.011 |
| (b) objectness x sigmoid(class logit) | 1 | 0.008 | 0.009 | 0.028 / 0.045 | 0.002 / 0.003 | 0.003 / 0.003 | 0.008 / 0.009 | 0.032 / 0.041 | 0.012 / 0.013 |
| (c) word `object`, same three | 1 | 0.001-0.004 | 0.002-0.006 | 0 | 0 | 0 | 0 | 0 | 0 |
| (d1) 80 names concatenated (257 tokens), one softmax | 1 | 0.008 | 0.010 | 0.000 / 0.001 | 0.001 / 0.001 | 0.017 / 0.019 | 0.003 / 0.004 | 0.001 / 0.001 | 0.002 / 0.002 |
| (d2) per-name softmax, outputs summed | 1 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 | 0 |
| (d3) per-name softmax, outputs averaged | 1 | 0.007 | 0.009 | 0.000 / 0.000 | 0.001 / 0.001 | 0.004 / 0.004 | 0.001 / 0.001 | 0.001 / 0.001 | 0.001 / 0.001 |

Class cells are AP / AP@0.5. The d rows are sigmoid(class logit) alone; multiplying in the single presence score makes them worse (d1 0.003, d3 0.002).

- **How the score is computed** (`Sam3DotProductScoring`): `text_mlp` + residual + LayerNorm per text token, mean pool over the valid tokens, `text_proj`; `query_proj(query) . that * 1/16`, clamped to +-12. The DETR encoder only fuses text into the image, never the other way: the text features that reach the scoring are the text encoder's own (checked: delta 0.0, and the formula reproduces the model's logits exactly on a class's own slot). So the class vectors for (b) are exact, and the only difference with (a) is which prompt the queries were decoded under.
- **Why (b) fails**: the queries of the `all_t8` slot carry "an object here", not "which one". Of the 2691 ground-truth boxes that some query covers at IoU >= 0.5, the right class is the argmax for 9.7% and in the top 5 for 28.1% (chance 1.25% and 6.25%); with the word `object` 0.5% and 4.1%. The class information is injected by the prompt through the cross-attention, so a query decoded under another prompt has none of it. Similar classes are not the issue (car and truck both sit at 0.003); everything is near chance.
- **Why (d) fails**: put in one slot, the names compete (d1) or flood (d2) the cross-attention: the model was trained with one concept per prompt and the DETR is not built to read 80 of them at once. Nothing breaks mechanically (the text side has no positional embedding, any length goes through; the 12 text cross-attentions are `detr_encoder.layers[*].cross_attn` and `detr_decoder.layers[*].text_cross_attn`; with a single span the block-wise version reproduces the stock logits to 0.2 in FP16), the output is just meaningless. Per-span softmax with a sum (d2) saturates every query; averaging (d3) is d1 diluted. The presence token is one number for the whole slot, so it cannot help either.
- **Time** (ms per image, decode only, same sync-and-time loop, shared laptop GPU, not cooled; the a/b and d runs are separate processes): (a) 80 slots in 16 passes of 5 = 1001; (b) 1 slot + [200 x 256]x[256 x 80] matmul = 60.5; d1 64.0, d2 71.6, d3 71.0 (257 text tokens instead of 8 cost about +4 ms). (a) is linear in N; the others are flat, but the quality is missing.

**Few classes in one slot** (`research/prompt_free/few_class.py`, 500 val images containing a subset class, imgsz 420, mAP over the subset; results `output/prompt_free_learned/fc_eval_420_n500.json`): one slot with N = 2 / 4 / 8 classes still fails, only later than at 80. Variants: d1 spans of separately encoded names, e1 one sentence `person. car.` (or ` , `), e2 hand-built `[BOS name EOS] x N` in one 32-token input (the text encoder is causal, so later segments see earlier ones), each also with block-wise text cross-attention (`_blk`).

| N | (a) N slots | best one slot | ms/img decode (a / one slot, `_blk`) |
|---|---|---|---|
| 2 | 0.314 | 0.189 (e2_blk; d1 0.186) | 62 / 57 (66) |
| 4 | 0.407 | 0.111 (d1; e1c 0.080) | 60 / 57-60 (66-68) |
| 8 | 0.446 | 0.047 (e1; d1 0.040, e2 0.042) | 77 / 57 (65-67) |

One class survives, the others go to ~0: at N = 2 car falls from 0.23 to 0.02-0.08 (e1 flips it, person drops instead), at N = 8 only person keeps 0.2-0.3. The sentence form and the BOS/EOS segments are no better than plain concatenation, block-wise attention does not rescue them, and multiplying in the presence score hurts every one-slot variant (a gains 0.01 from it). Verdict: no N works, it breaks at N = 2; a few classes in one slot is not worth more tries without training, and the time saved is small (a is nearly flat in N here, 19 ms at N = 8).
A per-token feature-dim concatenation (N x 256 per token, cut afterwards) cannot work without retraining: the DETR hidden size is 256, so the cross-attention K/V projections (256 -> 256) and everything downstream expect exactly 256 features per token; a wider token has no weights to read it.

**Fused text, no training** (`research/prompt_free/fuse_text.py`, same protocol but first 250 images per subset; `output/prompt_free_learned/ft_eval_420_n250*.json`, logs `ft_eval*.log`): also fails. mAP N = 2 / 4 / 8 (baseline a at n250: 0.350 / 0.447 / 0.494):
- Token-wise mean / sum / max of the class texts, or one mean-pooled token, with any labelling (sigmoid, objectness x softmax, argmax) and any calibration (global class mean, z-score, per image, over confident queries): best 0.182 / 0.138 / 0.021. Calibration moves mAP by < 0.01.
- Groups (one tokmean slot per group): text-similarity clusters 0.175 (N4, 2 slots) / 0.151 (N8, 4 slots); hand groups person / car bus bicycle / dog cat / cup chair 0.232 (N8, 4 slots; person 0.40 = a, cat 0.57, dog 0.47, car 0.05, bicycle 0.05). The best no-training result, still under half of a.
- Per-class compute after a fused DETR encoder (decoder per class, or only the last 1-3 decoder layers per class): 0.177 / 0.130 / 0.018, identical whether 1 or 6 layers are per class. **The DETR encoder is where the class is lost**: the fused-text memory already favours one class, and no decoder-side or scoring-side trick brings the other back.
- Semantic-seg head per class on the fused memory, class = mean probability in the box: 0.174 / 0.145 / 0.018. No CLIP-aligned vision head exists in the checkpoint (only the text tower's unused 1024->512 `text_projection`), so zero-shot ROI classification on ViT features is not possible.
- Time (eager PyTorch, decode only, ms/img): a 63 / 60 / 75, one fused slot 56-58, hybrids 53-66, sem 74-86; eager decoding is launch-bound, so N slots cost little more than one (75 vs 58 at N = 8): the saving is small even if quality were there. Untested: the encoder per class with a shared fused decoder (the inverse of hdec).

What to try next, in order of how likely it is to work:
1. **Group slots, not one**: cluster the 80 name embeddings into 4-8 groups and give each group a trained prompt (`learn_prompt.py train --slots K`, with the group as the target instead of "any object"), then label inside a group by the dot product. A group slot's queries at least know the neighbourhood (vehicle, animal, ...), which is what (b) lacks. Test first with hand groups (`voc_s4_t8` exists) before clustering.
2. **A small trained projection on cached queries** of the one slot (200 x 256 -> 80, linear or 2-layer MLP, trained on COCO train with the query-to-ground-truth match of `learn_prompt.py`): the 28% top-5 says the class information is mostly absent, so expect a modest gain; cheap (cache the queries, no ViT or DETR in the loop) and it measures how much class information the `all_t8` queries hold.
3. **Train the prompt and the class heads together** (a slot told "object" whose queries must also be class-separable, multi-label loss on the class logits): the only version where one slot can reach (a); it is a training project, not a probe.

### Less clutter: accessory-free training and post-processes (2026-12-21)


**Decision (2026-12-21, the user): `all_t8` stays the prompt-free prompt; no accessory-free retraining.** The `nohand_t8` engine was deleted (rebuild with `learn_prompt.py train --drop ...` if ever needed); the lever kept is the score threshold (about 0.3 for few boxes).
**Verdict: nothing training-free works, and retraining helps only a little.** `all_t8` at score >= 0.15 draws 25 boxes per image, and only 25% of them match a GT box (30% sit mostly inside a GT box without matching it, 44% elsewhere); at >= 0.3 it is 7.9 per image (51% / 15% / 34%). Dropping GT classes from training (`learn_prompt.py train --drop a,b`, the dropped objects become negatives; same recipe, same cached images) keeps recall and moves clutter by about 10%: `noacc_t8` (backpack, umbrella, handbag, tie, suitcase) is no better than `all_t8` (accessory recall 0.589 against 0.594, dets 7.8 against 7.9 at 0.3, AP 0.455 against 0.475: the five classes were helping the score), `nohand_t8` (those plus cell phone, remote, tennis racket, baseball bat, baseball glove, frisbee, toothbrush) is the best of them (AP 0.490, 7.0 dets at 0.3 with 55% matched, 23.0 at 0.15, non-accessory recall 0.756 against 0.760, accessory recall 0.561 against 0.594). The containment suppression costs 0.15-0.17 recall at every setting: COCO is full of small GT boxes inside a larger one (cups on a table, people in a bus or in front of a truck), and a detector that finds them is punished. Minimum box area removes mostly real small objects too (COCO "small" GT, under 1% of the frame, are 58% found at top 100; 0.001 keeps 54%, 0.003 42%, 0.01 15%) and leaves medium and large recall untouched (0.973 / 0.993) while cutting dets per image by 14% (0.001), 33% (0.003), 55% (0.01) at 0.15. The part-like share does not move with the area filter (0.28-0.30): those boxes are not small. The score threshold is the remaining lever: 0.3 gives 7-8 boxes per image.

`prompt_free/clutter.py <names> --post t:r[:minarea]` (no GPU, reads `dets_*.json`; `n` = off) prints these numbers; results in `output/prompt_free_learned/clutter.json`. Containment `t:r` = drop a detection with intersection / own area >= t inside a higher-scoring one while its area <= r x that one's. 500 val2017 images, 420, class-less NMS 0.7, top 100; recall at IoU 0.5 with no score threshold; dets and shares at score >= 0.15 / >= 0.3; "part" = unmatched with intersection / own area >= 0.8 with a GT box.

| prompt / post-process | R all / VOC / non-VOC | R accessory (5 cls) / other | R small / med / large | AP@0.5 | dets/img 0.15 (matched/part/other) | dets/img 0.3 (matched/part/other) |
|---|---|---|---|---|---|---|
| `all_t8` | 0.751 / 0.780 / 0.711 | 0.594 / 0.760 | 0.584 / 0.973 / 0.993 | 0.475 | 25.1 (.25/.30/.44) | 7.9 (.51/.15/.34) |
| `all_t8` + contain 0.9:0.25 | 0.588 / 0.659 / 0.489 | 0.394 / 0.599 | 0.391 / 0.810 / 0.978 | 0.418 | 15.5 (.32/.17/.51) | 6.7 (.53/.10/.37) |
| `all_t8` + contain 0.9:0.1 | 0.613 / 0.681 / 0.518 | 0.444 / 0.622 | 0.405 / 0.857 / 0.993 | 0.429 | 17.1 (.31/.21/.49) | 7.0 (.52/.11/.36) |
| `all_t8` + contain 0.8:0.5 (0.8:0.25, 0.9:0.5) | 0.554 (0.579, 0.567) | 0.317 / 0.566 | n/a | 0.402 | 12.9 (.36/.12/.53) | 6.4 |
| `all_t8` + minarea 0.001 | 0.728 / 0.751 / 0.695 | 0.583 / 0.736 | 0.543 / 0.973 / 0.993 | 0.479 | 21.7 (.29/.30/.41) | 7.4 (.53/.15/.32) |
| `all_t8` + minarea 0.003 | 0.656 / 0.674 / 0.631 | 0.528 / 0.663 | 0.418 / 0.973 / 0.993 | 0.451 | 16.9 (.33/.28/.39) | 6.5 (.57/.13/.30) |
| `all_t8` + minarea 0.005 | 0.598 / 0.610 / 0.581 | 0.511 / 0.603 | 0.317 / 0.973 / 0.993 | 0.421 | 14.5 (.35/.27/.38) | 6.0 (.58/.12/.30) |
| `all_t8` + minarea 0.01 | 0.502 / 0.510 / 0.490 | 0.444 / 0.505 | 0.152 / 0.970 / 0.993 | 0.370 | 11.4 (.38/.25/.37) | 5.0 (.60/.12/.28) |
| `all_t8` + contain 0.9:0.25 + minarea 0.003 | 0.529 / 0.583 / 0.454 | 0.344 / 0.539 | 0.288 / 0.810 / 0.978 | 0.398 | 11.2 (.40/.16/.44) | 5.6 (.59/.09/.32) |
| `noacc_t8` | 0.747 / 0.777 / 0.704 | 0.589 / 0.755 | 0.576 / 0.974 / 0.993 | 0.455 | 24.4 (.25/.29/.46) | 7.8 (.50/.15/.36) |
| `noacc_t8` + contain 0.9:0.25 | 0.583 / 0.649 / 0.491 | 0.372 / 0.594 | 0.385 / 0.806 / 0.971 | 0.400 | 14.8 (.33/.16/.51) | 6.7 (.52/.10/.38) |
| `noacc_t8` + minarea 0.003 | 0.653 / 0.667 / 0.633 | 0.522 / 0.660 | 0.413 / 0.974 / 0.993 | 0.433 | 16.7 (.33/.27/.40) | 6.4 (.56/.13/.32) |
| **`nohand_t8`** | 0.746 / 0.776 / 0.704 | 0.561 / 0.756 | 0.573 / 0.973 / 0.998 | **0.490** | 23.0 (.27/.28/.45) | 7.0 (.55/.14/.31) |
| `nohand_t8` + contain 0.9:0.25 | 0.571 / 0.654 / 0.454 | 0.344 / 0.583 | 0.368 / 0.794 / 0.978 | 0.427 | 13.9 (.35/.16/.49) | 6.1 (.57/.09/.33) |
| `nohand_t8` + minarea 0.001 | 0.724 / 0.749 / 0.688 | 0.550 / 0.733 | 0.535 / 0.973 / 0.998 | 0.494 | 20.0 (.31/.28/.41) | 6.7 (.58/.13/.29) |
| `nohand_t8` + minarea 0.003 | 0.652 / 0.672 / 0.623 | 0.511 / 0.659 | 0.410 / 0.973 / 0.998 | 0.466 | 15.7 (.35/.26/.39) | 5.9 (.62/.11/.27) |

Chosen: `nohand_t8` alone (or with `minarea 0.001` as a parser option if the user wants fewer tiny boxes at -0.02 recall), score threshold 0.3 for fewer boxes. Engine `weight/sam3_420_baked_object_nohand_t8` (built with `--output-dir`: the folder name comes from the label `object`), engine vs eager: R@0.5 0.747 / AP 0.491 / 7.0 dets at 0.3 against 0.746 / 0.490 / 7.0. The "part-like" share is a proxy: a person's head box inside the person GT counts, but so does a correct small object the annotators missed; look at the video before trusting it.

## 5. Boxes at imgsz != 1008: the grid and the size patch

**Verdict: shipped** (part of `fix = true`): the 71/72 decoder grid and the box size in cells / 72, both the identity at 1008, grounded in the trained geometry. Against the stock 1008 model's own boxes at 420: width bias -14.1% -> -4.3% (median -11.3% -> -1.6%), mean IoU to the 1008 box 0.764 -> 0.810, 1008 objects lost 63% -> 51%, invented boxes 494 -> 251. For objects wider than about 4 cells of the grid the bias is gone at every size from 336 to 1260; what is left is a bias on small objects that lives in the DETR stage ("Residual after the fix" below). Scripts in `box_fix/`.

The checkpoint was trained at imgsz 1008 only: a 72 x 72 grid of feature cells (14 px each). Run at another grid H, the decoder is outside the one geometry it knows and the boxes come out shifted toward the top-left and too small, smoothly in H (width bias against the 1008 model -14% at 336-504, -11% at 700, +8% at 1260). `fix.py` (in `export.py` before 2026-12-19) puts the decoder back into the trained geometry with two patches, applied at **module import time**, baked into every exported engine, both the identity at H = 72:

1. **Grid (centre).** `Sam3DetrDecoder._get_coords` returns `arange(0,H)/(H-1) * 71/72`: the cell coordinates end at the trained 71/72 for any H. This fixes the box *centre*.
2. **Size.** The decoder learned that a box of normalized width w covers w x 72 cells. At grid H it covers w x H cells, so the size the query is told (the w, h part of the sine embedding of its reference box, `Sam3SinePositionEmbedding.encode_boxes`) is given in cells / 72: `w x H/72`, `h x H/72`. The centre is left alone. The factor is the ratio of the two grids, nothing is tuned. Switch: `fix.BOX_SIZE_FIX` (research scripts turn it off to test their own variants).

Why the size patch is geometry and not a fitted constant:
- only w and h matter: scaling them alone does everything the full box scale did, scaling the centre alone does nothing;
- inside the training distribution, at 1008, mis-stating the size by 72/H on purpose (`fix.SIZE_GRID`, `residual.py s<H>`) reproduces the shrink of grid H with nothing fitted: at 1008 told the size as the stock decoder sees it at 420, the width bias by 1008 box width (0-32 / 32-64 / 64-128 / 128-256 / 256+ px) is -35.8 / -25.4 / -15.9 / -9.2 / -2.8%, against -22.6 / -27.6 / -21.5 / -11.6 / -6.4% for the stock decoder at 420 (same ViT fixes); 336 (s24) and 700 (s50) follow the same pattern. Most of the shrink is the trained decoder's own response to a mis-stated size.

### Evidence

Method (since 2026-12-21, the user's call): the reference is the stock 1008 model's own output, not COCO labels; SAM3 is a general model and the goal of a fix is the 1008 behaviour. COCO val2017, the first 300 images (by id) with a non-crowd label of person, car, dog or cup; the prompts are those classes present; eager FP16, NMS 0.6. The stock 1008 run (`fix = false`) gives 1784 detections with score >= 0.5. Each is paired with the best-IoU detection of the same class and image from the variant (score >= 0.5, IoU >= 0.5); unpaired 1008 detections are lost, unpaired variant detections are invented. Per pair: deltas of the edges, centre, width and height in % of the 1008 box and in 1008-frame pixels; bias = mean and median, scatter = std and p90 of |delta|; bins by the 1008 box width in 1008 pixels. Scripts: `box_fix/residual.py` (GPU, writes the detections of each run to `output/box_residual/dets/`) and `box_fix/residual_vs1008.py` (CPU, the comparison; all runs in `box_fix/residual_vs1008.csv`). The only COCO-label row is the 1008 model itself (`box_fix/residual_gt.csv`): recall 0.854 at score >= 0.5, AP@0.5 0.905 (mean of the 4 classes), width / height error of the labelled pairs -1.7 / +0.5%, mean IoU 0.868. `box_fix/compare_bus.py` draws bus.jpg against the 1008 model (`box_fix/sam3_bus_before_after_ref_*.jpg`).

Width bias in % (mean / median), mean IoU to the 1008 box, 1008 objects lost, invented boxes; `fix = false` (stock) against `fix = true`. At 336 the ViT fixes are the identity (one 24-window), so the change there is the two box patches alone.

| imgsz | stock width | stock IoU / lost / invented | fix width | fix IoU / lost / invented |
|---|---|---|---|---|
| 336 | -14.9 / -11.9 | 0.743 / 72% / 534 | -4.4 / -1.6 | 0.795 / 61% / 301 |
| 420 | -14.1 / -11.3 | 0.764 / 63% / 494 | -4.3 / -1.6 | 0.810 / 51% / 251 |
| 504 | -14.1 / -12.5 | 0.770 / 52% / 461 | -4.4 / -1.8 | 0.824 / 42% / 199 |
| 560 | -13.9 / -12.3 | 0.773 / 43% / 351 | -4.7 / -2.3 | 0.837 / 35% / 146 |
| 672 | -12.1 / -10.4 | 0.795 / 28% / 196 | -3.4 / -1.3 | 0.868 / 26% / 108 |
| 700 | -11.2 / -9.3 | 0.805 / 26% / 185 | -3.1 / -1.1 | 0.875 / 26% / 121 |
| 840 | -6.6 / -5.3 | 0.870 / 16% / 112 | -1.9 / -0.5 | 0.909 / 17% / 100 |
| 1008 | identity | 1 / 0 / 0 | 0.0 / 0.0 | 0.959 / 8% / 84 |
| 1260 | +8.2 / +6.2 | 0.868 / 7% / 212 | +0.8 / 0.0 | 0.911 / 9% / 159 |

Height follows width at about half the size (420: -7.7% stock, -2.2% fixed, median +0.1%); the stock centre is shifted toward the top-left by 4-6% of the box at 336-700 (the right and bottom edges come in by 17-32 px of the 1008 frame at 336-420, almost independent of the box size), and the 71/72 grid brings it within 1%. At 1008 `fix = true` is not exactly stock: the global ViT layers get RoPE steps of 1 instead of 1/3 (section 7); the boxes have no bias (width 0.0%, std 4.4%) but 7.6% of the 1008 objects drop under score 0.5 (89% of them are still there below it) and 84 appear: that is the floor any `fix = true` row carries.

Where it is not (bisection at 420 and 700, width bias of the fixed decoder by 1008 box width 32-64 / 64-128 px, the bins where a residual is left):
- **Content resolution**: the same 420 image pasted into a grey 1008 canvas and run at 1008 (`420p`) has no bias (+1.6 / -0.3%, 700p +0.9 / +0.2%), IoU 0.871, only 29% lost (700p: 14%). The pixels are not the limit.
- **The ViT grid**: the ViT on that canvas, its features cropped to the 30 x 30 content cells and the DETR encoder and decoder run at 30 (`420p crop`) gives back the native 420 numbers (-10.5 / -5.4% against -10.0 / -4.7%, lost 49% against 51%; 700: -3.9 / -1.8% against -3.5 / -2.0%). The rest of the error is in the DETR stage.
- **Aspect stretch**: the image is stretched to a square at 1008 too, so against the 1008 model it cancels: the bias is the same on landscape and portrait images (420 width -4.6 / -2.9%, 700 -3.2 / -3.0%).
- **The RPB grid alone** (`nosize`, the 71/72 grid without the size patch): fixes the centre (420: -5.2% -> +1.5%) and leaves the size (-14.5% -> -13.7%).

Inside the decoder (420, against the 1008 model):

| variant | lost | invented | IoU | width bias mean / median | width by 1008 box width 0-32 / 32-64 / 64-128 / 128-256 / 256+ |
|---|---|---|---|---|---|
| stock decoder (ViT fixes kept) | 62% | 480 | 0.759 | -14.5 / -12.0 | -22.6 / -27.6 / -21.5 / -11.6 / -6.4 |
| shipped (`fix = true`) | 51% | 251 | 0.810 | -4.3 / -1.6 | -20.2 / -10.0 / -4.7 / +0.4 / +0.5 |
| key sine in the 72 frame (`k72e`, decoder and DETR encoder), shipped otherwise | 70% | 103 | 0.806 | -7.3 / -4.9 | -20.9 / -14.0 / -8.8 / -3.7 / -2.2 |
| the same without the box patches | 80% | 342 | 0.708 | -19.0 / -17.8 | |
| query centre and key sine both in the 72 frame (`qxy+k72`, decoder only) | 52% | 239 | 0.809 | -4.9 / -1.9 | -22.2 / -11.3 / -5.2 / +0.7 / +0.7 |
| RPB deltas in cells / 72 (`rpbc`, `fix.RPB_CELLS`) | 55% | 123 | 0.786 | +10.2 / +10.7 | +21.5 / +14.1 / +12.9 / +10.7 / +2.3 |
| the whole decoder in the 72 frame (`rpbc+gstock+qxy+k72e`) | 70% | 57 | 0.829 | -0.7 / +1.1 | -11.6 / -3.5 / +1.6 / +2.8 / -1.0 |

Only the query side helps: a consistent frame for the query centre and the keys changes nothing (`qxy+k72`), moving the DETR encoder's positions into the 72 frame loses objects, and the RPB in cells overshoots at every size (336 +12.0%, 700 +3.9%).

Rejected along the way: RPB distances in cells (`rpbc` above); global RoPE in cells and the absolute position embedding resampled from 72 x 72 (no change); the whole decoder in the 72 frame (lost 70%); `wbias`, a constant width/height bias on the box head tuned at one size, which does not transfer to other sizes.

### Residual after the fix (2026-12-21)

**Verdict: the shipped pair leaves no size bias on objects wider than about 4 cells of the grid, at any size; the earlier "30% the mis-scaling does not reproduce" was measured against labels on large boxes and does not exist against the 1008 model. What is left is a bias on small objects (and the extra lost objects) that lives in the DETR encoder + decoder running over a short token field, not in a mis-scaled constant: running the same DETR stage over the trained 72 x 72 field with the small grid's ViT features in one corner (`pad72`) removes it at 336, 420 and 700, at 1.5-3x the eager head time. Not shipped, not wired into `export.py`; the user decides.**

Bias and scatter of `fix = true` against the 1008 model, by 1008 box width (px of the 1008 frame; a 1008 cell is 14 px, a 420 cell 33.6 px): width bias mean, width std / p90 |delta| in %, IoU, lost.

| imgsz | 0-32 | 32-64 | 64-128 | 128-256 | 256+ |
|---|---|---|---|---|---|
| 336 | -24.2, 20 / 41, 0.60, 96% | -15.4, 17 / 40, 0.65, 80% | -7.0, 12 / 22, 0.74, 46% | -0.5, 13 / 19, 0.83, 13% | +0.9, 9 / 13, 0.89, 5% |
| 420 | -20.2, 18 / 37, 0.63, 91% | -10.0, 16 / 32, 0.69, 59% | -4.7, 11 / 19, 0.79, 30% | +0.4, 10 / 14, 0.87, 9% | +0.5, 7 / 9, 0.92, 5% |
| 700 | -7.0, 11 / 21, 0.76, 49% | -3.5, 8 / 13, 0.85, 30% | -2.0, 6 / 8, 0.91, 8% | -1.2, 8 / 6, 0.93, 5% | -0.4, 5 / 3, 0.96, 4% |

The bias is the residual a fix can remove; the scatter (std 5-10% on large boxes, 10-18% on small ones) is what a smaller grid costs anyway: even the pasted 420 image at 1008 keeps a width std of 6-13% and p90 of 3-19% by bin. In px the small-object bias is 0.07-0.15 cell of the small grid per box (420: about 2 px of the 420 image; 700: 1 px of the 700 image), mostly the left edge moving in.

Bisection of the small-object bias (420, width bias at 32-64 / 64-128 px, lost):

| run | what changes | 32-64 | 64-128 | lost |
|---|---|---|---|---|
| shipped | | -10.0 | -4.7 | 51% |
| decoder layers 2 / 4 instead of 5 (`l2`, `l4`) | where it appears | -16.2 / -10.3 | -5.8 / -4.0 | 55% / 54% |
| `420p` | 420 pixels, everything at 72 | +1.6 | -0.3 | 29% |
| `420p crop` | ViT at 72, DETR stage at 30 | -10.5 | -5.4 | 49% |
| `420p cropd` | ViT and DETR encoder at 72, decoder at 30 | -13.0 | -7.2 | 66% |
| `e72d30` | 420 features upsampled to 72 for the DETR encoder, decoder at 30 | -14.1 | -3.8 | 61% |
| `e72d72` | 420 features upsampled to 72, everything at 72 | -25.6 | -17.8 | 66% |
| `c72` | the 30 x 30 cells alone placed in the 72-cell frame (positions, RPB grid, box units) | +5.0 | +5.5 | 54% |
| **`pad72`** | the 30 x 30 features in the top-left of a 72 x 72 map of the ViT features of a grey 1008 image, DETR stage at 72 | **+0.7** | **-0.3** | **37%** |
| `pad72z` | the same, zeros instead of grey features | -2.1 | -2.5 | 40% |

Reading: the refinement layers shrink the bias but stop at layer 4; the ViT and the pixels are not the cause (`crop`, `420p`); upsampling the features to 72 is wrong (the features carry the object extent in cells of their own grid, `e72d72`); the 72-cell frame without the other tokens overshoots and loses objects (`c72`, and `rpbc+gstock+qxy+k72e` above). Only the full trained token field works, so the remaining bias is a property of attention over 900 tokens instead of 5184 (the share of attention and context the padding tokens take at training), not of a coordinate or a scale: no grid-derived exponent or constant can remove it, which is why every scaling variant either undershoots small boxes or overshoots large ones.

`pad72` across sizes (against the 1008 model; `fix = true` in brackets):

| imgsz | width bias mean / median | by 1008 box width 0-32 / 32-64 / 64-128 / 128-256 / 256+ | IoU | lost | invented | score change |
|---|---|---|---|---|---|---|
| 336 | -0.3 / +0.1 (-4.4 / -1.6) | +3.1 / -0.3 / -0.9 / -1.7 / 0.0 | 0.863 (0.795) | 43% (61%) | 69 (301) | -0.11 (-0.13) |
| 420 | +0.2 / +0.3 (-4.3 / -1.6) | +2.2 / +0.7 / -0.3 / -0.4 / -0.5 | 0.886 (0.810) | 37% (51%) | 67 (251) | -0.09 (-0.08) |
| 700 | +0.7 / +0.4 (-3.1 / -1.1) | +2.9 / +0.9 / -0.1 / -0.9 / -0.4 | 0.914 (0.875) | 20% (26%) | 87 (121) | -0.05 (-0.04) |

Height bias is +0.1 to +0.2% everywhere, the centre within 1.3%. It is grounded (the trained 72 x 72 geometry, box patches the identity, nothing tuned; the grey map is the model's own ViT output for an empty 1008 frame) and brings 420 close to the pasted-into-1008 run (IoU 0.886 against 0.871, lost 37% against 29%) while keeping the 420 ViT. The price is the head: eager FP16 (`box_fix/pad72_time.py`, `_Head.rows` with masks) 1 row 61 -> 92 ms at 420, 4 rows 74 -> 226 ms; at 700 4 rows 121 -> 226 ms (the ViT is 94 ms at 420, 238 ms at 700); a TensorRT engine is needed for real numbers. To ship it the head would also need fpn0 / fpn1 padded to 288 / 144 (masks), the grey maps as constants (fpn2 2.6 MB in fp16), boxes x 72/H clamped to the content and the masks cropped to it. The research version is `residual.py` (`pad72`).


## 6. Sub-block pruning: `prune.py` (formerly `--prune`)

**Verdict: per config, through `prune.py`; no fixed list ships.** The fixed list of 16 ViT sub-blocks (the old `--prune`) is 20% faster for -0.03 AP@0.5 on `person` at 420 but breaks other classes (dog -0.25, 20 invented boxes): it was ranked on person/car/chair, and which blocks a model can lose depends on the classes. Since 2026-12-19 `prune.py <config> --images DIR` ranks the 64 ViT sub-blocks for that config's classes and imgsz on the user's own images, against the unpruned model's detections (no labels), keeps blocks while the mean same-object score drop stays under `--max-drop` (0.02) with nothing gone or invented, and writes the list into `<config>_pruned.txt`. Verified end to end on 2026-12-21 (below): 4-6 sub-blocks per config cost about 6-8% of the time and at most 0.01 AP@0.5. Results of the old list and its panels in `prune/`.


A sub-block is switched off by replacing it with zero, so only the residual passes and the block is not in the ONNX at all. 106 sub-blocks = ViT 64 (32 layers x attention, mlp) + DETR encoder 18 + decoder 24. No retraining.

**What shipped until 2026-12-19:** `export.py --prune` (set-classes and open-text, off by default) left 16 ViT sub-blocks out, `mlp:27, mlp:26, attention:24, attention:22, mlp:25, mlp:20, mlp:19, mlp:31, attention:26, attention:25, mlp:24, mlp:30, attention:28, attention:23, attention:29, mlp:29`, printed a warning and added `_pruned` to the engine folder. In the tables below the columns are named after the number of blocks cut: `--prune` is the 16 column; 6, 10 and 14 were built to find the limit. (It was the default for a few hours on 2026-11-13 and went back to opt-in.) The same list can still be built by writing it into a config's `prune = ...`.

### What a cut costs

`tools/compare.py engines` (then `research/compare_engines.py`): the pruned engine and the unpruned one on the same 300 COCO val2017 images (685 labelled people), class `person`, imgsz 420, FP16, score threshold 0.5.

| | unpruned | 6 blocks | 10 blocks | 14 blocks | **16 blocks (`--prune`)** |
|---|---|---|---|---|---|
| **Speed**, batch 1 | 84.3 ms | 78.0 ms (-7.5%) | 72.9 ms (-13.5%) | 69.3 ms (-17.8%) | 67.2 ms (-20.3%) |
| batch 4 | 317 ms | 293 ms | 274 ms | 260 ms | 250 ms (-21%) |
| **Recall**: labelled people found with score >= 0.5 | 0.628 (430) | 0.620 (425) | 0.619 (424) | 0.613 (420) | 0.591 (405) |
| **Precision**: boxes over 0.5 that are a labelled person | 0.741 | 0.731 | 0.715 | 0.718 | 0.699 |
| **AP@0.5** (recall and precision over all thresholds) | 0.653 | 0.645 | 0.646 | 0.634 | 0.623 |
| **Same object, score change**: mean | | -0.011 | -0.021 | -0.049 | -0.067 |
| median | | -0.004 | -0.008 | -0.026 | -0.042 |
| the worst 10% of objects lose more than | | 0.053 | 0.092 | 0.152 | 0.186 |
| **Objects that fall under 0.5** (found, but now below the threshold) | | 4.8% | 7.5% | 12.1% | 14.5% |
| **Objects gone** (no box at all any more), of 627 | | 0 | 0 | 1 | 0 |
| **New boxes over 0.5**: real people the unpruned engine scored lower | | 4 | 9 | 14 | 11 |
| boxes the unpruned engine also had, under 0.5, with no label | | 23 | 49 | 62 | 68 |
| **invented** (no label, and the unpruned engine had no box there at all) | | 0 | 0 | 0 | 1 |

How to read it:
- **Speed** is about 1.3% per ViT sub-block, the same at batch 1 and 4 and at imgsz 700. Measured 2026-11-13 with the GPU between 52 and 70 C, two rounds within 1% of each other. (A first attempt right after a series of builds ran at 79-83 C and read 106 ms for the unpruned engine: this laptop throttles, let it cool before timing.)
- **The same object keeps its box and loses a little score.** With 10 blocks cut the typical object loses 0.008, one object in ten loses more than 0.09, and a few lose almost everything (the worst went from about 0.8 to 0.05). No object disappears; what happens is that 7.5% of them slip under the 0.5 threshold. That is the whole recall loss (424 instead of 430 of 685), and lowering the threshold gets most of it back.
- **Pruning does not hallucinate.** Up to 14 blocks not one box appeared where the unpruned engine had nothing (one did at 16). What does happen is the mirror image of the point above: scores move in both directions, so some boxes the unpruned engine held just under 0.5 rise over it. A few of those are real people (recall gained), most are not labelled (precision 0.741 -> 0.715): doubtful boxes that were already there, now counted.
- **Is 10 the maximum?** It is where it still costs almost nothing: AP 0.646 against 0.653, as good as 6. At 14 every number is worse (AP 0.634, 12% of the objects under the threshold, the first object lost) and at 16 it is clearly too much: recall 0.591 (25 people fewer), AP 0.623, one object in seven under the threshold and the first invented box. There is no cliff, the cost grows by about 0.005 of score per block. 10 is where almost nothing is lost; 16 is the limit of the option: 20% faster for 0.04-0.07 of score per object, to be used with a lower score threshold (at 0.5 it finds 405 people instead of 430). More than 16 was not measured as an engine; the eager search had the mean score at 0.52 with 20 blocks.
- **Lowering the threshold gives the recall back, not the precision.** `--prune` at a 0.4 threshold finds exactly as many people as the unpruned engine at 0.5 (430 of 685, recall 0.628), but with 298 boxes that match no label instead of 150 (precision 0.591 against 0.741); at 0.45: recall 0.610, precision 0.649. The scores of true and doubtful boxes do not drop by the same amount, so the shift cannot be undone by one threshold.

### `prune.py` run end to end (2026-12-21)

20 COCO val2017 images (outside the first 300) for `person`, 24 images (6 each with person, dog, cat, car) for the 4-class set; 420, fix on, eager FP16. The ranking takes about 4 s per sub-block at 20 images, 7 minutes with the greedy pass (the 1 min per sub-block of the stopped run was the load and a busy GPU; no change to the script was needed). Both lists were chosen by the script's rule (`--max-drop 0.02`, nothing gone or invented) and ended at 6 sub-blocks: `person` = `mlp:21, mlp:30, attention:25, mlp:29, attention:26, mlp:24`; person+dog+cat+car = `mlp:29, mlp:24, mlp:30, mlp:28, attention:25, attention:21`. Both rank late MLPs and `attention:25` as the cheapest cuts. Engines were built for the first 2, 4, 6 of each list (plus the top 8 single cuts for `person`) and compared on COCO val2017 300 images with `tools/compare.py engines --boot 1000` (dog and cat 1500 images, only 6 and 10 labelled dogs and cats in the first 300); ms are the median of 3 `tools/bench.py` runs, one engine per process, GPU under 70 C (`prune/run_2026-12-21.csv`).

| engine | blocks cut | ms b1 | ms b4 | AP@0.5 person (685) | dog (63, n 1500) | cat (65, n 1500) | car (67) |
|---|---|---|---|---|---|---|---|
| person | 0 | 64.7 | 213.7 | 0.666 | | | |
| person | 2 | 62.9 | 207.8 | 0.657 (-0.009 [-0.019, -0.000]) | | | |
| person | 4 | 61.2 | 201.9 | 0.658 (-0.008 [-0.017, +0.001]) | | | |
| person | 6 | 59.5 | 196.3 | 0.657 (-0.009 [-0.017, -0.001]) | | | |
| person | 8 (top singles) | 57.9 | 190.3 | 0.642 (-0.024 [-0.035, -0.012]), 2 gone, 2 invented | | | |
| 4 classes | 0 | 78.6 | 274.6 | 0.666 | 0.879 | 0.946 | 0.536 |
| 4 classes | 2 | 77.1 | 269.0 | 0.663 (-0.003) | | | 0.553 (+0.017) |
| 4 classes | 4 | 75.4 | 263.5 | 0.664 (-0.002) | 0.880 (+0.001 [-0.010, +0.014]) | 0.947 (+0.001) | 0.563 (+0.027) |
| 4 classes | 6 | 73.6 | 257.5 | 0.667 (+0.001 [-0.010, +0.011]) | 0.867 (-0.012 [-0.035, +0.006]) | 0.953 (+0.007) | 0.553 (+0.017) |

- **Worth it, modestly:** about 0.85 ms (1.3%) per sub-block at batch 1 and 2.9 ms per batch of 4, 1 class or 4: 6 blocks = -8% (1 class), -6% (4 classes). Less than the old 16-block list (-20%) and no broken class: no object gone and nothing invented in any k <= 6 engine, `dog` is held (the old list lost 0.25).
- **The cost is a few hundredths of score on a few objects**, not AP: the 4-class k6 engine moves the mean score of the same object by -0.01 (person) and -0.02 (dog), 9% of the dogs fall under 0.5 (0 of them labelled), 14 doubtful dog boxes cross 0.5 (none labelled). Every AP CI of the 4-class engines contains 0.
- **The ranking set matters more than k.** The 20-image `person` list (63 reference boxes) cost the engine a significant -0.009 even at 2 blocks, while the 24-image 4-class list (128 boxes, mixed classes) cost `person` nothing at 6. Rank on many boxes of varied classes (a 4-class list is probably fine for `person` alone, not tested); `--n 20` is too few for a single class.
- **k = 8 passes the limit** (`person`: gone 2, invented 2, AP -0.024), where the script's greedy pass had stopped at 6: the rule `--max-drop 0.02` with nothing gone or invented is the right stop.
- Recommendation: use `prune.py` per config on 20+ images with the class mix of the deployment, keep what it takes (about 6 blocks), check with `compare.py engines` on the classes that matter. It buys about 6-8% (5 ms at 1 class) for at most 0.01 AP; it is not a lever for a big saving. For more, a smaller imgsz is cheaper (section 7).

### At imgsz 700

The same comparison with both engines exported at 700 (`--max-batch 4`), same 300 images:

| | unpruned @700 | 16 blocks @700 | for reference: unpruned @420 | 16 blocks @420 |
|---|---|---|---|---|
| Speed, batch 1 | 190.9 ms | 150.3 ms (-21.3%) | 84.3 ms | 67.2 ms (-20.3%) |
| Recall at 0.5 | 0.815 (558) | 0.793 (543) | 0.628 (430) | 0.591 (405) |
| Precision at 0.5 | 0.780 | 0.781 | 0.741 | 0.699 |
| AP@0.5 | 0.832 | 0.823 | 0.653 | 0.623 |
| Same object, score change: mean / median | | -0.042 / -0.022 | | -0.067 / -0.042 |
| Objects that fall under 0.5 | | 10.7% | | 14.5% |
| Objects gone / boxes invented | | 0 / 0 | | 0 / 1 |

- **The low numbers at 420 were the resolution, not the pruning:** 700 finds 558 of the 685 people where 420 finds 430.
- **Pruning costs less at 700:** AP -0.009 instead of -0.030, precision unchanged, the score of an object drops by 0.04 instead of 0.07. With more cells per object the remaining layers have more to work with. At a 0.4 threshold the pruned 700 engine has recall 0.829 and precision 0.709, against 0.839 and 0.718 unpruned.
- So the pruned engine at 700 (150 ms) is far more accurate than the unpruned 420 engine (84 ms), and pruning is the cheaper way to pay for a larger imgsz. The block order was ranked at 420 and still works at 700.

### With `--fix` (2026-12-19)

`tools/compare.py engines --boot` on 1000 COCO val2017 images, imgsz 420, score 0.5, fix vs fix + `--prune` (TensorRT 11.5; results in `prune/engines.csv`, timings in `prune/bench.csv`; panels `prune/vis_person.jpg`, `prune/vis_multi.jpg` and score histograms `prune/score_shift_*.png`, made by `tools/vis.py`):

| class (labels) | AP@0.5 | change [95% CI] | recall | precision | same object: mean / median score change | TP under 0.5 / gone / invented |
|---|---|---|---|---|---|---|
| person, 1-class engine (2199) | 0.665 -> 0.635 | -0.031 [-0.041, -0.020] | 0.636 -> 0.594 | 0.752 -> 0.740 | -0.065 / -0.036 | 312 / 6 / 4 |
| person, 5-class engine | 0.667 -> 0.634 | -0.033 [-0.043, -0.022] | 0.636 -> 0.593 | 0.752 -> 0.736 | -0.065 / -0.037 | 308 / 7 / 4 |
| car (345) | 0.434 -> 0.376 | -0.059 [-0.084, -0.034] | 0.496 -> 0.429 | 0.493 -> 0.457 | -0.052 / -0.036 | 73 / 2 / 0 |
| chair (391) | 0.483 -> 0.415 | -0.068 [-0.110, -0.026] | 0.512 -> 0.448 | 0.509 -> 0.464 | -0.102 / -0.067 | 118 / 2 / 4 |
| cup (185) | 0.536 -> 0.499 | -0.037 [-0.070, -0.009] | 0.562 -> 0.530 | 0.464 -> 0.441 | -0.081 / -0.048 | 48 / 3 / 5 |
| dog (40) | 0.879 -> 0.627 | -0.252 [-0.379, -0.106] | 0.875 -> 0.800 | 0.761 -> 0.464 | -0.155 / -0.100 | 10 / 0 / 20 |

Speed (two rounds, GPU 59-62 C at the start): `person` 68 -> 54 ms at batch 1, 225-230 -> 178 ms at batch 4 (-21 to -23%); the 5-class engine 88-90 -> 75-76 ms, 317-322 -> 270 ms (-15%).

- For `person` the fixes neither add to nor take from the cost of pruning: -0.031 now, -0.030 on the old engines (table above, 300 images).
- The loss is the same kind as before: scores drop, boxes stay. It sits in small and middle-sized objects (14-56 px in a 420 frame: people in crowds and on stands, far away, partly hidden; chairs in rows, cups on tables); objects over 112 px keep their score.
- Other classes pay more than `person`. `dog` breaks: large, clear dogs fall from 0.9 to 0.2-0.5, and 20 boxes appear where the unpruned engine had nothing. The blocks were ranked on person/car/chair, and size does not explain the dog loss. This is why the fixed list was dropped for per-config ranking (`prune.py`).

### Other blocks

`research/prune_search.py` (removed; `git show 216c018:research/prune_search.py`, its single-cut ranking now lives in `prune.py`) cut each of the 106 sub-blocks alone (eager FP16, imgsz 420, classes person/car/chair) and ranks them by what happens to the unpruned detections.

- **DETR encoder and decoder: no.** Alone, several are harmless (`enc.cross_attn:2,3`, `dec.text_cross_attn:0,5`, `dec.vision_cross_attn:4`, `dec.self_attn:3`: score change within ±0.01). Together they are not: on top of 10 ViT cuts, 4 more take the mean score from 0.74 to 0.63, 8 to 0.53, 10 to 0.42. And there is nothing to gain: all 18 encoder/decoder cuts of the first study saved 1.2 ms of 84 in a one-class engine (measured: 76.1 ms with them, 77.3 ms without, scores 0.23 lower). The worst single cuts of the whole model are here too: `dec.vision_cross_attn:0` (-0.24), `enc.mlp:2` (-0.15).
- **ViT: the damage is cumulative.** No single ViT cut loses a box, and single-cut ranks do not add up, so the script also picks blocks greedily (at each step the one that costs the least score given those already cut): `mlp:21, mlp:29, mlp:28, attention:27, mlp:24, attention:26, attention:21, mlp:25, attention:24` took the mean score 0.739 -> 0.683 in 9 steps (stopped there: 5 minutes a step). That is the same slope as the shipped list (about -0.006 per block), from a partly different set: layers 19-31 are interchangeable to this precision, and no clever choice of blocks beats the slope. The early layers (0-8) and the global-attention layers 7 and 15 rank last.
- **Neck, mask head, text encoder:** they have no residual sub-blocks to switch off. The text encoder is not in the runtime path of a set-classes engine at all.

Why the decoder looked the most prunable in the eager study: only the decoder has a cluster of sub-blocks pointing the same way, `dectext:0,1,2` + `decself:1,2` (VIF 18-38); cutting the whole cluster costs about 49% of the sum of the individual errors. ViT and encoder sub-blocks are nearly independent (VIF ~1-2). The correlation matrix finds clusters but does not predict the error of cutting several stages at once (off by up to ~7x): it has to be measured.

Background, the first study (coco128, oracle prompts, PyTorch eager, imgsz 420 and 1008; its scripts were removed): about 24 of 106 sub-blocks could be cut "with no recall lost" when boxes were matched whatever their score, for 9-15% in eager mode. Real engines showed where that held (ViT) and where it hid a collapse of the scores (encoder, decoder).

Still open: the ranking at 1008 and for other classes than person, mean ablation (replace a block by its mean output instead of 0), which may give the scores back.

## 7. ViT patch size, window size and padding (2026-12)

**Verdict: shipped as `fix = true`** (the export config default, with section 5): the 24-patch window stretched over the grid instead of padded, one RoPE position per patch in every layer; same accuracy, 25-35% faster at 420. The patch size is not a knob (accuracy follows the patch count); windows under 20 patches, masked or sliding windows and other global-RoPE steps were dropped. Scripts and results in `window/`.


Measured on TensorRT 11.5: the 11.4 engines do not load there and were rebuilt from their ONNX; they reproduce the section 5/8 numbers (420: AP@0.5 0.654, 700: 0.829). Eager runs: `window/patch_size.py` (300 COCO val2017 images, `person`, score 0.5, FP16; results `window/patch_size.csv`, one row per run, per-image rows of the 1000-image runs in `window/patch_size_rows.npz` for `tools/compare.py runs <run name>`; plot `window/window_sweep.png`, `window/window_sweep_plot.py`; console log of the patch-size runs `window/patch_size.log`). Engines: `tools/compare.py engines` (boxes of every engine rescaled to a 420 frame, `--boot` paired bootstrap over images, `--classes/--cls` for one slot of a multi-class engine) and `tools/bench.py --engines` (GPU at 52-61 C at every start, two rounds within 1%). Results: `window/engines.csv` (one row per engine per comparison, with the per-object and bootstrap columns) and `window/bench.csv`.

### The number of patches decides, not their size

At the same grid H = 50, 700 px with patch 14 and 1000 px with patch 20 (patch kernel resized with FlexiViT PI-resize) give AP@0.5 0.837 and 0.834 with the box patches, 0.772 and 0.771 without. At 420 px, patch 10 (H = 42) reaches 0.788 against 0.655 for patch 14 (H = 30), the same as resizing the image to 588. So the patch stays 14 and H is set with `--imgsz`.

### Window attention pads the grid

28 of the 32 ViT layers attend inside 24 x 24 windows (3 x 3 of them at the trained H = 72); layers 7, 15, 23, 31 are global. transformers pads the grid with zeros up to a multiple of 24, and the pad tokens take part as keys. TensorRT time follows the padded grid: one step for H <= 24, a second for 25-48, a third for 49-72.

TensorRT time of a stretched window against the padded stock grid (`person`, batch 1 / 4): 420 88.0 -> 63.6 ms / 320 -> 213; 448 90.2 -> 67.3 / 334 -> 232; 700 203.5 -> about 150. On grids that are a whole number of 24-windows (336, 672, 1008) the two are the same graph.

### The three fixes at 420, one by one

Eager, 300 COCO images, `person` `car` `dog` `cup` (oracle prompts), against the stock 1008 detections of the same images (`research/box_fix/residual.py`, `residual_vs1008.py`); AP is COCO AP against the labels (`eval_gt.py`). Grid = 71/72 decoder grid, size = box size x H/72, window = one ViT window over the whole grid with one RoPE position per patch (off: stock padded ViT and squeezed RoPE). Lost = stock-1008 objects with no pair; invented = detections with no stock-1008 pair; bias = mean of (box - stock 1008 box) / stock 1008 box over the pairs.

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

The size patch carries the width and height bias (-14% -> -4%, -8% -> -2%), halves the invented boxes (494 -> 294) and is worth +0.073 AP alone; the grid patch alone is +0.035 AP and moves IoU more than the size patch does (+0.024 against +0.005) because it removes the top-left shift of the centres, and on top of size it adds +0.084 AP, so together +0.157, more than the sum. The window changes IoU, lost and invented by at most 0.005, 1.1 points and 14 whatever else is on (AP +0.007 to +0.008) and does not touch the bias; it is a speed fix. Against stock 1008 the three together still lose 51% of the objects, mostly small ones (section 7, imgsz table below).

### RoPE positions

Windowed layers are trained with positions 0..23 (one per token); global layers with 72 positions squeezed into 0..23.67 (steps of 1/3), and `export.py` gives them steps of 24/H. A window w != 24 built through the layer's own `precompute_positions` gets `arange(w) x 24/w`, the same 0..24 span with stretched steps: at w = 10 (420, 3 x 3 windows) AP fell to 0.283 from 0.655, at w = 14 (588) to 0.771. With positions 0..w-1 ("raw", the trained spacing) the same windows give 0.603 and 0.802. Positions beyond the trained range are harmless: one global window at 420 (0..29) and 588 (0..41), and global layers at 1008 with steps of 1 (0..71: 0.878 against 0.874). For the 4 global layers interp (24/H), 1/3 and 1 per token are close: `one` is 0.000-0.019 under `interp` in eager runs (300 images, 420 to 840), and on TensorRT at 420 with one global window -0.006 [-0.012, -0.000] (1000 images; mean score change of the same object -0.008, nothing lost or invented). Since 2026-12-19 `one` is the default anyway (the user's call): every layer gets one position per patch, which is simpler to reason about, and the difference is far below what the user counts as noise.

### Why the step matters in windowed layers and not in global ones (2026-12-21)

`research/rope/survey.py` (stock 1008, 12 COCO images, per layer and head) and `research/box_fix/residual.py 1008s:ship --vit ...` (300 images, against stock 1008).
- Q/K share per rotary band (high j 0-4, >= 0.1 rad per position; mid 5-9; low 10-15): windowed 0.34 / 0.27 / 0.39, global 0.39 / 0.26 / 0.35. The global layers do not keep their Q/K in the low bands.
- Attention: windowed mean distance 9.4 cells, 24% of the mass within 3 cells (uniform: 6%); global 27 cells, 12% within 3 (uniform: 0.7%), 69% beyond 12 (layers 23, 31: 85%, 81%).
- Stretching the positions changes the attention rows more in the global layers (total variation 0.41 at x3) than in the windowed ones (0.27 at x2.4), nearly all of it through the high band (0.39, 0.26; low band 0.005).
- Global step (IoU to stock / lost / invented / AP): 1 0.959 / 7.6% / 84 / 0.703; 1/4 0.979 / 4.0% / 39 / 0.707; all positions 0: 0.939 / 13.1% / 79 / 0.691. At 672 stock every step is within 0.01 AP (interp 0.487, 1/3 0.477, 1 0.478, 1/4 0.478), off 0.449.
- Windowed scale, all 28 layers: x1.5 0.950 / 6.1% / 101 / 0.709; x2.4 0.887 / 52.5% / 66 / 0.501; x0.5 0.901 / 33.1% / 57 / 0.629; off 0.773 / 97.1% / 46 / 0.047. x2.4 in only 4 windowed layers (6, 14, 22, 30 or 0-3): 0.963 / 5.4% / 61 / 0.707 and 0.961 / 5.0% / 59 / 0.701, like global x3.
- Per layer the attention output (after o_proj) moves as much in both kinds: |delta| / |output| 0.40 global (x3), 0.38 windowed (x2.4).

Conclusion: the low-band explanation is wrong, and so is "global layers do not care". A global layer is as step-sensitive as a windowed one (same band split, larger attention change, same output change); x2.4 in 4 windowed layers costs what x3 in the 4 global layers costs. The difference is the count: a wrong step in 28 layers compounds, in 4 it is a perturbation the rest of the network absorbs (even all 4 global layers at position 0: -0.015 AP). The effect grows with the distance of the step from 1/3, so 1/4 is closer to stock than 1; `one` stays (the user's call, within noise at 672).

### Minimum window (2026-12-19)

Windows under 20 patches lose accuracy (16-18 patches cost about 0.02 AP@0.5 on people); from 20 up the loss was within noise and larger windows were never worse, so the stretched window never goes below 24, and below one window (imgsz < 336) the padded 24-window is kept.

### What ships (defaults since 2026-12-19, the user's call)

`fix = true` in the export config (default; `--fix` on the command line before the configs) gathers the four imgsz != 1008 fixes: the 71/72 decoder grid and the box size in cells / 72 (section 5), the stretched ViT window and one RoPE position per patch. `fix = false` exports stock SAM3 for comparison (no box patches, 24-patch windows padded, global RoPE squeezed into 0..24) and adds `_stock` to the engine folder. There are no separate window and RoPE settings; research scripts set the module globals of `fix.py` (`fix.VIT_WINDOW`, `GLOBAL_ROPE`, `BOX_SIZE_FIX`, or `fix.set_fix`; in `export.py` before 2026-12-19).

- Window (`VIT_WINDOW = "auto"`): n = max(1, H // 24) windows per side of max(24, ceil(H / n)). Below imgsz 336 (H < 24) one 24-window, padded as stock; 336-658 one global window; 672-994 2 x 2 of 24-35; 1008 3 x 3 of 24 as trained. A remainder of up to n - 1 patches is still zero-padded (not masked) in the engine.
- RoPE: windows use positions 0..w-1, the 4 global layers one position per patch (`GLOBAL_ROPE = "one"`; `interp`, `third` for experiments).
- Checks (`window/engines/check_export5.log`, `fwd_cmp.log`): the default forward is bit-identical to the matching eager research configurations at 280, 420, 588 (global w42) and 700 (w25); `--no-fix` is bit-identical to the pre-2026-12 `export.py` with its box patches switched off, and window 24 + `interp` with the box patches to that code's own default. Eager twin with the masked and sliding variants: `window/window_attn.py`; research scripts that set windows themselves pin `fix.VIT_WINDOW = "24"`.
- Not measured: open-text and prompt-free accuracy with the new defaults, the DeepStream pipelines on TensorRT 11.5.

### Conclusion: the four fixes at 420 (2026-12-19)

Settings: stock = `fix = false`; box = the two box patches only (window 24 padded, global `interp`); fix = all four (default).

Speed:
- 1-class `person` engine: 90 -> 67 ms at batch 1, 328 -> 215 ms at batch 4 (old default engine against the fixed one; two rounds, cool GPU).
- 5-class engine, from a bench stopped during its second round (GPU up to 79 C at batch 4): stock 133-139 ms, box 135-138 ms, fix 98-102 ms; at batch 4 stock 503-528 ms, box 506-520 ms, fix 331 ms.
- The box patches cost nothing; all of the speed comes from the window.

- **Grid (71/72).** The decoder learned cell centres on a 72-cell grid whose last cell sits at 71/72. The stock code stretches any grid to end at 1, which pulls boxes toward the top-left. `arange(H)/(H-1) x 71/72` restores the trained end points and is the identity at H = 72. Alone it is worth +0.013, because the boxes are still too small for IoU 0.5; on top of the size patch it adds +0.056.
- **Size (x H/72).** The w, h half of each reference box's sine embedding was learned in units of 1/72 of the image per cell. At H cells the same object covers fewer cells, so w, h x H/72 gives the decoder the cell count it was trained on (identity at 1008). This patch carries most of the +0.15 to +0.20 per class.
- **Stretched window.** Stock pads H = 30 up to 48. Three of the four 24-windows then see a thin strip, 61% of the tokens are zero keys, and TensorRT pays for a 48 x 48 grid. With n = max(1, H // 24) windows per side of at least 24 patches (one window at 336-658, 2 x 2 at 672-994, the trained 3 x 3 at 1008), windows are never smaller than in training and carry no padding. AP is unchanged (fix - box within noise for every class) and the engine runs 25-35% faster. Windows under 20 patches lose accuracy; 24 is the user's minimum. Below H 24 the padded window stays, because the pad tokens help there (+0.023 at 280).
- **Raw RoPE.** Every layer gets one position per patch. In windowed layers this is what makes stretched windows work: the stock `precompute_positions` squeezes any window into 0..24, which costs up to 0.37 AP at w10. At w24 it is the identity. In the 4 global layers `one` and `interp` are within 0.01 of each other, and `one` was chosen for consistency. It is the only fix that is not the identity at 1008: steps of 1 instead of 1/3 in the global layers, 0.878 against 0.874 on 300 images.

### AP and fidelity at 336, 672 and 1008 (2026-12-21)

Same 300 images and metrics as above; stock = `fix = false` (`336s`), fixed = `fix = true` as shipped. IoU per 1008 box width in pixels (0-32 / 32-64 / 64-128 / 128-256 / 256+).

| imgsz | fix | IoU | lost | invented | w bias | h bias | IoU by size bin | AP | AP50 |
|---|---|---|---|---|---|---|---|---|---|
| 336 | stock | 0.743 | 72.5% | 534 | -14.9% | -7.8% | .60 .55 .63 .72 .83 | 0.228 | 0.392 |
| 336 | fix | 0.795 | 61.3% | 301 | -4.4% | -1.4% | .60 .65 .74 .83 .89 | 0.361 | 0.565 |
| 672 | stock | 0.795 | 27.5% | 196 | -12.1% | -6.9% | .63 .71 .83 .90 .94 | 0.487 | 0.790 |
| 672 | fix | 0.868 | 26.3% | 108 | -3.5% | -1.6% | .75 .83 .90 .93 .96 | 0.618 | 0.874 |
| 1008 | fix | 0.959 | 7.6% | 84 | 0.0% | -0.1% | .94 .96 .97 .98 .98 | 0.703 | 0.903 |

Stock 1008 itself: AP 0.706, AP50 0.903. Objects under 64 px at 1008 are what is lost: at 672 (fix) 51% of those under 32 px and 30% of 32-64 px, at 336 96% and 81%.

## 8. Dropped directions

**Verdict: not pursued.** Each line gives the numbers that decided it. Scripts and results were removed in the cleanup of 2026-12-19; recover them with `git show 216c018:<path>`.

| direction | what decided it | removed |
|---|---|---|
| BF16 engines | NaN on every output, 26% slower anyway (section 2) | `research/bf16_probe.py` |
| Generic text prompts ("object", "thing", ...) for class-agnostic detection | recall 0.21-0.42 against 0.90 with the true class names (section 4); remeasured 2026-12-21: box R@0.5 (top 100) 0.49-0.56, AP@0.5 0.04-0.07 against 0.75 / 0.47 for a learned prompt (section 4) | `research/generic_prompts.py`, `.log` |
| Decoder queries classified in the text space (could one prompt-free pass name classes?) | the query matched to a label, scored against all 80 COCO names by the model's own dot product, is right 0-2.6% of the time top-1 (chance 1.3%), whatever prompt decoded it: the queries do not live in the text space | `research/query_text_space.py`, `.log` |
| SAM3.1 | the detector shows the same box shrink as SAM3 (420 width -10.3%, 71/72 grid -8.9%, 1008 -1.0%), but the multiplex checkpoint has a different architecture and is not supported | `research/results_pairs_sam31/` |
| A constant width/height bias (`wbias`) instead of the size patch | right at the size it was tuned on (420: -0.4%), +4.7% at 700 and +7.9% at 1008 (section 5) | `research/wbias_run*.log`, `results_pairs/*wbias*` |
| The width error left after the fixes (-4 to -6% at 420) | -2 to -3% of it is there at 1008 too, for every size of object (the model against COCO's box style); the rest is objects under 1-2 patches (people under 14 px: -23% at 420, -13% at 588, 0% at 1008). It depends on the size in patches, so no constant is grounded: only a larger imgsz helps | none |
| Patch sizes other than 14 (resampled patch embedding: 10, 12, 20) | accuracy follows the patch count, not the patch size (section 7) | `research/patch_size/*_p10_*`, `_p12_`, `_p20_` results |
| ViT windows: masked pad keys, sliding 24-windows, global RoPE in steps of 1/3 (`third`) | within noise of the plain padded window (section 7); windows under 20 patches lose accuracy, so the stretched window never goes below 24 | `*_slide*`, `*gthird*` results (the masked and minimum-window runs stay in `window/patch_size.csv`) |
| imgsz that is not a multiple of 14, tiny grids (H = 1-3), grid shapes per stage | probes from 2026-10 whose results were never written down; what ships does not rest on them (`--imgsz` is trimmed down to a multiple of 14, 280 is the measured minimum) | `research/floor_imgsz.py`, `tiny_imgsz.py`, `grid_shapes.py` |
| One-off engine and eager visualisers on coco128 / bus.jpg | coco128 is gone; `tools/compare.py` and `tools/vis.py` replace them on COCO val2017 | `research/eval_engine_person.py`, `infer_engine_bus.py`, `render_coco.py`, `compare_vis.py`, `prompt_free_levers.py` (its results are in section 4) |

## 9. Masks: the parser crop and the prompt cross-attention (2026-12-20)

**Verdict: shipped, both.** The DeepStream parser now resamples the 36 x 36 image-wide mask over the exact box (it used to cut whole cells and stretch them, shrinking every mask), and `export.py` now runs the stock mask head's prompt cross-attention it used to leave out. 420 `person` engine through the parser on COCO: mask IoU vs GT 0.545 -> 0.675, mask area vs GT 0.65 -> 0.87. Boxes and scores unchanged. Engines built before 2026-12-20 lack the cross-attention: re-export them; the parser fix needs only `libnvdsinfer_sam3.so` rebuilt (`deepstream/trt11/setup.sh`, or its last `g++` line).

- **No shift anywhere in the model.** Eager FP16, first 200 COCO val2017 images with person/car/dog/cup, 420/700/1008, fix on and off (`mask_fix/run.py`, `analyze.py`): the full-resolution mask's centroid is within 0.004 of the box (<= 0.5 px at 420) of GT and of the 1008 stock mask of the same object. The 420 engine places its 36 x 36 masks like eager (mask IoU median 0.996, centroid 0.0000, area 1.000). The fixes of sections 5 and 7 help masks only through the box: at 420 stock the mask itself is fine but the box it is cut to is 14% too narrow and shifted up-left.
- **The shrink was the parser** (`NvDsInferParseSAM3Full`): it took cells floor(x1)..ceil(x2) of the 36 x 36 mask and nvdsosd stretched them into the box, squeezing the mask by up to 2 cells (2 x 11.7 px at 420) per axis: area 0.64-0.75 of GT, a 5-10% empty margin on every side, and per object a pull toward whichever side rounded more. Now the mask is sampled bilinearly (half-pixel centres, edge-clamped) exactly over the box at ceil(box size in cells x 2) (`MASK_OVERSAMPLE`; x1 loses 0.014 IoU, x4 or the box size in pixels gain only 0.002 more). Output convention unchanged: a float mask covering the box.
- **The prompt cross-attention.** `Sam3MaskDecoder` lets the DETR encoder's image tokens attend to the prompt (`prompt_cross_attn` after `prompt_cross_attn_norm`, residual) before the pixel decoder; `DynamicVisionDecoderWrapper` skipped it. With it the wrapper equals transformers' `Sam3Model` at 1008 fix off (`mask_fix/hf_check.py`, 5 images: mask IoU 0.999-1.000, without 0.943-0.980; box diff <= 0.001, score diff <= 0.002, fp16 noise). It sits after the decoder, so it cannot move boxes or scores; it runs on `safe_mask`, so set-classes and open-text (empty slots included) both get it. Masks grow toward GT (eager 420 fix, area 0.905 -> 0.942, IoU +0.019; 1008 stock +0.007). Cost: one cross-attention over the 32 text tokens, < 1% of the forward (section 10).
- **Engine check** (420 `person`, rebuilt `fix = true`): `tools/compare.py engines` against the old engine, 300 images: AP@0.5 0.666 both, paired bootstrap -0.001 [-0.003, +0.003]; same object mean 0.000, worst -0.055 (one object), none gone, none invented. Masks (`mask_fix/engine_masks.py`, 200 images, person pairs matched by box IoU >= 0.5):

| engine | mask as drawn | n | mask IoU vs GT | area pred/GT |
|---|---|---|---|---|
| old | 36x36 image-wide, resized to the frame | 496 | 0.662 | 0.842 |
| old | old parser crop | 496 | 0.545 | 0.650 |
| old | new parser crop | 496 | 0.654 | 0.829 |
| new (+ cross-attn) | 36x36 image-wide, resized to the frame | 497 | 0.681 | 0.888 |
| new (+ cross-attn) | old parser crop | 497 | 0.565 | 0.692 |
| new (+ cross-attn) | new parser crop | 497 | 0.675 | 0.874 |

- What is left: 36 x 36 itself costs 0.07-0.09 mask IoU against the full-resolution logits (most at 1008, where a cell is 28 px of the input, and on small objects). A larger mask output would change the engine contract; not done.

## 10. Where the time goes: SAM3 block by block (2026-12-20)

**Verdict: measured, nothing changed.** The ViT is 61-78% of the TensorRT time (54-68% windowed + 7.5-10% global layers), the DETR decoder 13-19%, the DETR encoder 3-9%, the whole mask head 3-6% and the FPN neck 2%. Detections-only would save about 1.7 ms of 61 at 420 with 1 class and about 5 of 79 with 4 classes (estimated from the per-layer attribution; no mask-less engine was built). Scripts and full tables: `profile/` (`eager.py`, `trt.py`, `table.py` -> `results.txt`).

TensorRT 11.5, `--dumpProfile --separateProfileRun`, per-layer times grouped back to blocks by the ONNX node names in the layer names; Myelin kernels without a name (half the time) go to the nearest named layer of the same Myelin graph, so a residual add + LayerNorm between two ViT layers lands in the earlier one; 1-4% stays unattributed (input cast, the `rep()` expands of the class slots, two pixel-decoder GroupNorms). Per-layer profiling adds 12-26% overhead, so block times are scaled to the unprofiled median. Context memory is the engine's (at its max profile batch: 16 for the 1-class engine, 4 for the 4-class one); the weights are another ~920 MB.

| block (TensorRT) | 420 b1 1 class | 420 b1 4 classes | 420 b4 1 class |
|---|---|---|---|
| patch embed + pos | 0.1 ms (0.2%) | 0.1 (0.2%) | 0.5 (0.2%) |
| ViT, 28 windowed layers | 37.1 (60.8%), 1.33 per layer | 42.7 (53.8%) | 144.9 (67.8%) |
| ViT, 4 global layers (7, 15, 23, 31) | 5.4 (8.8%), 1.34 per layer | 6.0 (7.5%) | 20.8 (9.7%) |
| FPN neck | 1.2 (2.0%) | 1.3 (1.7%) | 4.8 (2.2%) |
| DETR encoder | 3.1 (5.1%) | 7.0 (8.8%) | 6.9 (3.2%) |
| DETR decoder + box/score heads | 11.7 (19.1%) | 14.1 (17.8%) | 28.1 (13.1%) |
| mask: prompt cross-attn | 0.45 (0.7%) | 0.48 (0.6%) | 0.62 (0.3%) |
| mask: pixel decoder | 0.85 (1.4%) | 3.2 (4.1%) | 3.7 (1.7%) |
| mask: instance projection, embedder + einsum, resize 36 | 0.39 (0.6%) | 1.3 (1.7%) | 1.4 (0.6%) |
| unattributed | 0.7 (1.1%) | 3.1 (3.9%) | 2.3 (1.1%) |
| total (GPU compute median) | 61.0 | 79.3 | 213.9 |
| execution context memory | 813 MiB | 490 MiB | 813 MiB |

Eager FP16 (CUDA events, each block alone on its real inputs; peak = what the block allocates on top of the 928 MB of weights; FLOPs from `torch.utils.flop_counter`):

| block (eager) | 420 b1 1 class | 420 b1 4 classes | 420 b4 1 class | 1008 b1 1 class |
|---|---|---|---|---|
| patch embed + pos | 0.9 ms, 6 MB, 1 GFLOP | 0.5, 6, 1 | 1.2, 21, 4 | 3.2, 30, 6 |
| ViT windowed (28) | 94.1 (52%), 27 MB, 793 | 86.7, 27, 793 | 353.7, 99, 3173 | 440.2 (69%), 142, 4376 |
| ViT global (4) | 12.1 (7%), 27 MB, 113 | 11.8, 26, 113 | 48.8, 99, 453 | 85.5 (13%), 145, 1017 |
| FPN neck | 2.9, 16 MB, 37 | 3.6, 16, 37 | 13.6, 58, 149 | 16.1, 82, 215 |
| DETR encoder | 12.5, 11 MB, 21 | 14.7, 39, 83 | 15.2, 40, 83 | 23.7, 56, 256 |
| DETR decoder + heads | 54.1 (30%), 15 MB, 8 | 49.3, 46, 33 | 48.4, 47, 33 | 43.8, 49, 21 |
| mask head (all five parts) | 4.5 (2.5%), 30 MB, 25 | 13.2 (7%), 58, 100 | 14.3, 58, 100 | 23.3, 163, 143 |
| end-to-end | 184 ms, peak 41 MB, 1.0 TFLOP | 197, 86, 1.16 | 525, 115, 4.0 | 618, 219, 6.0 |
| text encoder (open-text only, per prompt change) | 21 ms, 675 MB of weights, 19 GFLOP | 21, 78 GFLOP | | 22 |

- **Caveat on these timings:** another program was using the GPU (25-38% utilisation, 1.4 GB) during the runs and the GPU sat at 66-84 C, so absolute ms are pessimistic and repeat to about ±15% (the same 420 engine timed 61, 68 and 81 ms in one afternoon); the shares are steadier than the ms. 1008 was not built as an engine (the user asked to skip long extra builds): eager only.
- **Class count.** Only the DETR encoder, decoder and mask head run per class slot (the ViT runs once per image). 1 -> 4 classes at 420 b1, TensorRT: encoder 3.1 -> 7.0 ms, decoder 11.7 -> 14.1, mask head 1.7 -> 5.0; total +18 ms, so each extra class costs about 6 ms. The pixel decoder (the one real cost in the mask head) scales linearly with the slots: 0.85 -> 3.2 ms.
- **Eager vs TensorRT.** The eager DETR decoder takes ~50 ms for 8-33 GFLOP whatever the case: it is many small ops (6 layers, box-relative position bias, ref-point MLP, per-layer heads) and launch-bound. TensorRT fuses them into ~485 Myelin kernels and still spends 12-14 ms there, the most per FLOP of any block. At 420 the windowed layers cost the same as the global ones (the stretched window is one 30 x 30 window = global, section 7); at 1008 a global layer costs 1.4x a windowed one (21.4 vs 15.7 ms eager).
- **What this suggests**, not tried: (1) the ViT is the bill: pruning sub-blocks (`prune.py`, section 6) or a smaller imgsz is where time comes from; a distilled or INT8 ViT would be the next lever (INT8 is outside the FP16 rule and would need the user); (2) the decoder is overhead-bound, not compute-bound: CUDA graphs in the runtime (measured below: no gain) or the heads on the last decoder layer only (done below: no gain); (3) the mask head is not a bottleneck (2-6%); dropping it saves ~3% at 1 class.

**Tried 2026-12-20, both without a gain (baked `person`, 420, FP16, `trtexec --loadEngine`, one engine per process, GPU at 58-61 C, another program holding ~1.65 GB and 32-40% of the GPU the whole time, so absolute ms are ~30% above the table above):**
- **Heads on the last decoder layer only** (`_decode` now runs `box_head` and `dot_product_scoring` on `intermediate_hidden_states[-1:]`, shipped in `export.py`). PyTorch forward old vs new (separate processes, same weights, batch 2): masks identical, scores and classes identical, 6 of 2400 box values one fp16 ulp apart (0.1 px; the 1-layer matmul picks another kernel than the 6-layer one). Engine vs the previous one on COCO val2017, 300 images: AP@0.5 0.666 both, every matched box and score identical (paired bootstrap [0, 0]). The ONNX has 15414 nodes against 15404 (the slices), so the graph did not shrink: TensorRT already dropped the unused layers. Median GPU compute, 3 runs each, old / new: batch 1 79.7, 80.7, 79.7 / 80.2, 79.3, 80.2 ms; batch 4 284.4, 292.4, 285.7 / 291.7, 277.0, 284.1 ms: same within the spread (about 2-3%). `baked_car_truck` and `text` were not re-exported (nothing to gain).
- **CUDA graphs** (`trtexec --useCudaGraph`, old engine, hot GPU 57-80 C, so noisy): batch 1 78.5 vs 78.9 ms, batch 4 about 2-3% lower (279 -> 275, 231 -> 223 ms in two runs), within noise; nothing to gain at b1. nvinfer has no switch for it, so it is not pursued.

## 11. Compact text slots: tried and dropped (2026-12-21)

**Verdict: dropped.** `compact_slots` (text mode) kept the `text` I/O and ran the DETR encoder, decoder and mask head only on the rows with a visible token (`nonzero`, `index_select`, `index_copy` into zeros; ViT unchanged). It was faster only with 1-2 used slots and slower with 5. The code is gone (commits `6c3dcd6`, `41eb833` hold it); `tools/bench_slots.py` and the text-engine support in `tools/trt_run.py` and `tools/compare.py` stay.

Timing (`tools/bench_slots.py`, ms per execution, 420, GPU cooled, laptop drift about +-10%):

| engine | b1, 1 slot | b1, 2 | b1, 5 | b4, 1 | b4, 2 | b4, 5 |
|---|---|---|---|---|---|---|
| text, current (always 5 slots) | 97.9 | 97.7 | 99.4 | 316.6 | 315.8 | 325.8 |
| text, compact | 89.4 | 96.1 | 120.9 | 248.5 | 291.1 | 397.2 |
| baked `person` (1 class) | 79.2 | | | 229.9 | | |

AP@0.5 on COCO val2017 `person` (300 images): baked 0.666, text 0.665, compact 0.664 (no loss).

Why dropped: the data-dependent shapes make the engine synchronise the host (`trtexec --useCudaGraph` fails with "cuStreamSynchronize ... while capturing"), take the DETR part out of Myelin's static fusion, and the gather/scatter costs more than a slot saves (22-26% slower at 5 slots, still 8-13% slower than `baked` at 1). A zero-row batch also fails in TensorRT, needing a forced slot 0. The split-engine direction (section 12) covers the same need.

## 12. `text` as split engines (2026-12-21)

**Verdict: shipped, `text` = contract `ovd/2`** (backbone, head, text encoder; the one-engine `text`/`ovd/1` export was removed, commit `d897e54` has it). The model is cut where the image features end: `vit.engine` (`pixel_values` -> `fpn0-2`, once per image), `head.engine` (DETR encoder + decoder + mask head over rows = (image, class) pairs, 5.7 ms per row at 420 on the RTX 3050 Ti), `text_encoder.engine`. The host repeats each image's features once per class that camera uses, so only classes in use cost anything and each camera has its own; a class change needs no engine reload.

Why: the one-engine `text` had `k_max` = 5 slots always computed (about 100 ms at batch 1 whatever the use) and, in `nvinfer`, a class change reloaded the 968 MB engine (11-15 s stall, wrong labels for ~4 s, no frames for ~17 s). The prototype in deepstream-ovd (`nvinfer` runs `vit.engine`, a Python probe runs `head.engine` on the GPU tensors of the output meta, a CUDA graph per row count) measured on 2 file cameras, interval 2: 45 fps total with masks, 51 without, against ~29 for the single engine; a class change took 0.2 s for classes seen before and 6.6 s for new ones (the 711 MB text encoder is loaded on demand), with no stall and no wrong label.

Checks (420, FP16): the unsplit PyTorch forward and backbone + head over rows are bit-identical (`tools/check_split.py`: max abs difference 0 in boxes, scores and masks over 6 COCO images x 3 prompts). Engines against PyTorch on rows with score > 0.3: box 0.22 px, score 0.009, mask 0.009 (all rows incl. junk queries: 367 px on a near-zero-score row, no meaning). Text encoder engine against PyTorch: features max abs 0.015, mask equal. COCO val2017 `person`, 300 images (`tools/compare.py engines`): baked 0.666, old single `text` 0.665, split `text` 0.664 (AP@0.5 minus the single engine -0.001, paired bootstrap 95% [-0.009, +0.005]; same objects: mean score change +0.000, 0 gone, 1 new real).

Head memory (`tools/bench_head.py`): the execution context asks for the scratch of the **largest profile shape**, not of the rows used: the engine built for `max_rows` 20 needs 962 MiB (978 MiB measured) even at R = 1, which was the "711 MB fixed" of the prototype. Memory follows `max_rows` at about 48 MiB per row, ms follows the rows run:

| head built for | device memory | context (VRAM taken) |
|---|---|---|
| max_rows 20 | 962 MiB | 978 MiB |
| max_rows 12 | 577 MiB | 592 MiB |
| max_rows 8 (shipped default) | 373 MiB | 390 MiB |
| max_rows 4 | 192 MiB | 208 MiB |

ms per call on the same engines (median of 30, GPU time): R=1 10.0, R=2 14.2, R=4 23.4, R=8 46.0, R=12 67.6, R=20 112 (about 5.7 ms per row plus 4 ms). `--memPoolSize=workspace:32` and `:128` at build fail ("could not find any implementation").  `max_rows` is a config key (default 8 = 4 cameras x 2 classes; `opt_rows` 4). Rows are summed over the cameras of one batch, so 4 cameras x 2 classes is the most the default serves.

Other findings: `nvinfer` only sets `bInferDone` for detector, classifier and segmentation networks and `nvtracker` needs it, so the backbone runs as a detector with a stub parser that returns no objects; `output-tensor-meta` + `disable-output-host-copy` leave the features on the GPU for the probe.

