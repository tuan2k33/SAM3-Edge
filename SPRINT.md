# SPRINT (2026-12-20)

## Doing
- 2026-12-20: the DeepStream side moved to deepstream-ovd; this repo is the exporter. Modes renamed to the contract's class modes (`baked`, `text`), prompt-free parked in `research/prompt_free/`, `research/` slimmed to CSVs, retired golden check removed (`tools/trt_run.py` holds what `compare.py`/`vis.py` used from it).
- 2026-12-20: masks fixed with the prompt cross-attention in the mask head (`research/NOTES.md` section 9): COCO val2017 `person` mask IoU 0.654 -> 0.675, boxes unchanged. SAM3 profiled block by block (section 10): heads on the last decoder layer only (shipped) and CUDA graphs give no speed-up.
- Rebuilt with the cross-attention and checked against the old engines (AP, boxes, masks identical or better): `sam3_420_baked_person`, `sam3_420_baked_car_truck`, `sam3_420_text`. `baked` class changes work over fake RTSP in deepstream-ovd; `text` class changes stall the stream (see Next).
- ViT window / RoPE study shipped as `fix = true` (sections 5 and 7); 420 engines re-exported.

- 2026-12-21: `compact_slots` (text engine computes only the used class slots, same I/O) built and measured, off by default: faster with 1-2 slots, slower with 5 (`research/NOTES.md` section 11). Not yet tried in deepstream-ovd's nvinfer.

## Decisions for the user
- Decided 2026-12-19: `fix = true` (default) = box patches + stretched 24-window (m = 24) + raw RoPE in all 32 ViT layers, `fix = false` = stock; default imgsz 420, recommended 420+, minimum 280. Raw RoPE in the 4 global layers costs about 0.006-0.008 AP@0.5 on TensorRT at 420/588: accepted.
- Decided 2026-12-20: modes named after the contract (`baked`, `text`); prompt-free parked as research (not on the contract); DeepStream in its own repo; live class changes without a new engine only in `text` mode.
- Decided 2026-12-20: the default imgsz stays 420 (small and good enough), not 672/700. No distillation. COCO val2017 via `tools/compare.py` is the reference check; the golden check and `coco128` are dropped.

## Next
- Decide with the user whether `text_compact` is worth shipping for 1-2 class deployments; check it in deepstream-ovd (`run_text.py` on `weight/sam3_420_text_compact`) first.
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd) as run_baked.py fps with masks vs `output-instance-mask=0`, which the profile did not cover.
- Fix the `text` live-change stall in deepstream-ovd: `nvinfer` reloads the 968 MB engine 11-15 s after a class change while the stream stalls, with the new labels on the old features until then (a fix is in progress there; tracked in its SPRINT).
- Waiting: `prune.py` (the lighter-ViT lever), written, not verified end to end (the 50-image test was stopped during the ranking, ~1 min per sub-block). Run it on a small set (e.g. `--n 20`), check the list with `tools/compare.py engines`, and consider ranking on fewer images to speed it up.
- Idea, not started: evaluate stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark, more complete labels than COCO); read its license and access terms first.
- Plan for other repos: a second exporter on the contract (Grounding DINO, Apache-2.0) in its own `<Model>-Edge` repo; deepstream-ovd tracks it. YOLOE dropped (AGPL-3.0).

## Sprint: INT8 (on hold)
- Waiting for the user: INT8 breaks the FP16 rule. Scope when it starts: which blocks (ViT first, 61-78% of the time), calibration set, accuracy budget against FP16 with `tools/compare.py engines`.
