# SPRINT (2026-12-20)

## Doing
- 2026-12-20: the DeepStream side moved to deepstream-ovd; this repo is the exporter. Modes renamed to the contract's class modes (`baked`, `text`), prompt-free parked in `research/prompt_free/`, `research/` slimmed to CSVs, retired golden check removed (`tools/trt_run.py` holds what `compare.py`/`vis.py` used from it).
- 2026-12-20: masks fixed with the prompt cross-attention in the mask head (`research/NOTES.md` section 9): COCO val2017 `person` mask IoU 0.654 -> 0.675, boxes unchanged. SAM3 profiled block by block (section 10): heads on the last decoder layer only (shipped) and CUDA graphs give no speed-up.
- Rebuilt with the cross-attention and checked against the old engines (AP, boxes, masks identical or better): `sam3_420_baked_person`, `sam3_420_baked_car_truck`, `sam3_420_text`. `baked` class changes work over fake RTSP in deepstream-ovd; `text` class changes stall the stream (see Next).
- ViT window / RoPE study shipped as `fix = true` (sections 5 and 7); 420 engines re-exported.

- 2026-12-21: compact text slots (only the used class slots through the DETR part) tried and dropped: faster with 1-2 slots, slower with 5, no CUDA graph (`research/NOTES.md` section 11), replaced by the split engines (section 12).

- 2026-12-21: prompt-free as a learned prompt (`research/NOTES.md` section 4): 8 text tokens trained on cached COCO features, model frozen, exported as a one-slot `baked` engine (`classes = object@output/prompt_free_learned/all_t8.pt`, new `label@path` class entries in `config.py`/`export.py`). COCO val2017 box R@0.5 (top 100) 0.751 (80 true names: 0.745), VOC-only training keeps non-VOC at 0.668; engine = eager, 78.6 ms like baked `person`. Scores run lower than with true names: threshold ~0.1-0.2.

## Decisions for the user
- Open 2026-12-21: un-park prompt-free as a learned-prompt `baked` engine (it fits `ovd/1` as is)? If yes: where the `.pt` lives (it is ignored by git now, `output/` only), and whether to train it longer or on more images first.
- Decided 2026-12-19: `fix = true` (default) = box patches + stretched 24-window (m = 24) + raw RoPE in all 32 ViT layers, `fix = false` = stock; minimum imgsz 280 (default and recommended sizes: 2026-12-21 below). Raw RoPE in the 4 global layers costs about 0.006-0.008 AP@0.5 on TensorRT at 420/588: accepted.
- Decided 2026-12-20: modes named after the contract (`baked`, `text`); prompt-free parked as research (not on the contract); DeepStream in its own repo; live class changes without a new engine only in `text` mode.
- Decided 2026-12-21: recommended imgsz 336 / 672 / 1008 (whole 24-windows, the ViT runs as trained); other sizes work through the stretched window at the user's own risk. Default imgsz 672 for now (was 420), to be confirmed after the AP re-check against 1008. Existing engines are 420 (`weight/sam3_420_*`). No distillation. COCO val2017 via `tools/compare.py` is the reference check; the golden check and `coco128` are dropped.

## Next
- 2026-12-21: re-measure the imgsz != 1008 fixes against the stock 1008 model's output (rule in CLAUDE.md) and put the numbers in place of the COCO-label ones: box fix (section 5, in progress with the residual study), then section 7 table "The three fixes at 420, one by one" (8 combinations). Then re-check AP at 336 / 672 / 1008 and settle the default imgsz (672 for now).
- Later: masks against the 1008 mask (section 9); 960/p20 vs 672/p14 box tightness; non-square inputs (`W x H`) for camera aspect ratios (1:1 / 2:1 / 4:1 grids, squash vs pad).
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd) as run_baked.py fps with masks vs `output-instance-mask=0`, which the profile did not cover.
- Done 2026-12-21: `text` is split (`ovd/2`, `research/NOTES.md` section 12): no reload on a class change, head memory 390 MiB at `max_rows` 8 (978 MiB at 20), AP 0.664 vs 0.665 single. End to end (2 file cameras): 50.8 fps total with masks, cached class change 0.5 s, new class 6.6 s, no stall (deepstream-ovd SPRINT). The old single-engine text files are in `weight/sam3_420_text_single`.
- 2026-12-21: `prune.py` run end to end (`research/NOTES.md` section 6): ranking takes 7 min at 20 images; 6 sub-blocks cut = -8% (1 class) / -6% (4 classes) ms at most -0.01 AP@0.5, dog/cat/car held; rank on 20+ images with the deployment's class mix (a 20-image single-class list cost person -0.009, the 4-class list nothing).
- Idea, not started: evaluate stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark, more complete labels than COCO); read its license and access terms first.
- Plan for other repos: a second exporter on the contract (Grounding DINO, Apache-2.0) in its own `<Model>-Edge` repo; deepstream-ovd tracks it. YOLOE dropped (AGPL-3.0).
