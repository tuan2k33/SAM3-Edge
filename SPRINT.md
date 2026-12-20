# SPRINT (2026-12-20)

## Doing
- 2026-12-20: DeepStream side moved to deepstream-ovd (history kept with filter-repo; private repo for now); this repo is the exporter. Modes renamed to the contract's class modes (`baked`, `text`), configs, engine folders and manifests with them. Prompt-free parked in `research/prompt_free/`. `export.py` no longer writes `config_infer.txt`/`labels.txt`. `research/` slimmed: raw per-run results of `box_fix/`, `window/`, `prune/` consolidated into CSV files.
- 2026-12-20: masks fixed (parser resamples over the exact box, mask head gained the stock prompt cross-attention; `research/NOTES.md` section 12) and SAM3 profiled block by block (section 13). `weight/sam3_420_baked_person` and `weight/sam3_420_baked_car_truck` are rebuilt with the cross-attention (car_truck vs the old engine, COCO val2017 300 images: AP@0.5 car 0.542, truck 0.500, every box and score identical); `sam3_420_text` rebuilt too (same day, see below).
- 2026-12-20: `sam3_420_text` re-exported with the cross-attention and replaced (old folder deleted). `output/reexport/text_check.py`, 30 COCO images, 5 prompts, score >= 0.3: text features identical (max abs diff 0); detections 400 old vs 398 new; same rows box diff mean 0.27 px (p99 2.6, max 12.9), score diff mean 0.0027 (max 0.19, a row at the threshold); mask IoU vs the baked `person` engine (slot person) mean 0.930 old -> 0.986 new. car_truck engine vs the eager PyTorch wrapper (same net, fix on, 420, 30 images): scores >= 0.7 mask IoU 0.9998, 0.5-0.7 0.965, 0.3-0.5 0.814 (low-score rows only); wrapper vs transformers `Sam3Model` at 1008 fix off, prompts car and truck: mask IoU 1.000, box diff <= 0.001. Over fake RTSP in deepstream-ovd both engines draw boxes, labels and masks correctly with per-camera filtering and live class changes.
- ViT window / RoPE study finished and shipped as `fix = true` (`research/NOTES.md` sections 7 and 10); 420 engines re-exported.

## Decisions for the user
- Decided 2026-12-19: `fix = true` (default) = box patches + stretched 24-window (m = 24) + raw RoPE in all 32 ViT layers, `fix = false` = stock; default imgsz 420, recommended 420+, minimum 280. Raw RoPE in the 4 global layers costs about 0.006-0.008 AP@0.5 on TensorRT at 420/588: accepted.
- Decided 2026-12-20: modes named after the contract (`baked`, `text`); prompt-free parked as research (not on the contract); DeepStream in its own repo; live class changes only in `text` mode.
- Decided 2026-12-20: the default imgsz stays 420 (small and good enough), not 672/700. No distillation. COCO val2017 via `tools/compare.py` is the reference check; the golden regeneration and `coco128` are dropped.

## Next
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd), which the profile did not cover.
- `text` accuracy with the new defaults (COCO val2017, `tools/compare.py`): rebuilt, not measured.
- Speed, from the profile (ViT 61-78% of TensorRT time, DETR decoder 13-19%, mask head 3-6%): `_decode` runs `box_head` and `dot_product_scoring` over all 6 decoder layers and keeps the last; compute them on the last layer only (must be bit-identical), then time it. Then CUDA graphs for the decoder's ~485 small kernels.
- Waiting: `prune.py` (the lighter-ViT lever), written, not verified end to end (the 50-image test was stopped during the ranking, ~1 min per sub-block). Run it on a small set (e.g. `--n 20`), check the list with `tools/compare.py engines`, and consider ranking on fewer images to speed it up.
- Idea, not started: evaluate stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark, more complete labels than COCO); read its license and access terms first.
- Plan for other repos: a second exporter on the contract (Grounding DINO, Apache-2.0) in its own `<Model>-Edge` repo; deepstream-ovd tracks it. YOLOE dropped (AGPL-3.0).

## Sprint: INT8 (on hold)
- Waiting for the user: INT8 breaks the FP16 rule. Scope when it starts: which blocks (ViT first, 61-78% of the time), calibration set, accuracy budget against FP16 with `tools/compare.py engines`.
