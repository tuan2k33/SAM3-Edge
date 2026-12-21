@README.md

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Docs, all English: `README.md` (users), `SPRINT.md` (state and plan), `research/NOTES.md` (the one research record: what was tried and measured, and why, one section per direction opening with its verdict; read the matching section before changing precision, the query count, prompt-free, pruning, the box fix, the ViT window or the masks). Do not add more Markdown files: extend these. A dropped direction gets a line in NOTES section 8 and its scripts are deleted; `research/` keeps only what a shipped decision rests on, by topic (`box_fix/`, `window/`, `prune/`, `mask_fix/`, `profile/`, `prompt_free/`), raw per-run results consolidated into CSV files next to the scripts that read them; reusable tools go to `tools/`. This repo only writes engines and `manifest.json`; it never imports from the pipeline repo. Historical engine names in NOTES and the result CSVs (`set-classes`, `open-text`) are the old names of `baked`, `text`.

## Environment

- `.venv` (Python 3.14) is layered on the shared `~/.dev/venv` through `_base_env.pth`: torch, tensorrt, transformers, onnx, onnxconverter-common come from the shared env; `.venv` itself adds ftfy, iopath, pybind11, pyyaml. Run everything with `.venv/bin/python`.
- No `requirements.txt` yet. Install into the project with `uv pip install --python .venv/bin/python ...`.
- An engine only loads in the TensorRT version that built it (11.4 engines do not load in 11.5): the ONNX is what travels, rebuild with `trtexec` from it.
- `test/data` is a symlink to the shared `~/.dev/data` (only add files there). It was wiped on 2026-11-28: `coco/val2017.zip` is back, `coco128` and the pedestrian videos are not.

## Rules

- **One environment:** TensorRT 11 and the project's `.venv` (Python 3.14) for everything. Never add a second TensorRT or Python: the user rejected that.
- **FP16 only**, engines and PyTorch tests alike (`model.half()`, pixel scaling in fp32). Never FP32, never `torch.autocast` over FP32 weights (spills out of the 4 GB GPU). BF16 was tried and dropped (`research/NOTES.md` section 2). The export itself traces the FP32 model on CPU (`device = cpu` in the configs, 3.4 GB does not fit the GPU) and converts the ONNX to FP16.
- Research scripts that require `HF_TOKEN` run from the local cache with `HF_TOKEN=offline HF_HUB_OFFLINE=1`; never read `.env`.
- Set `HF_HUB_OFFLINE=1` when exporting from the local HF cache (`[Load]` 20-36 min -> ~15 s). The machine has 7 GB RAM: the export process can be OOM-killed while `trtexec` runs (the child keeps going, check `sam3.engine`); `--set trt_args="--memPoolSize=workspace:1536 --builderOptimizationLevel=1"` and `--skip-trt` (ONNX only) help.
- `run_trtexec` reuses `weight/timing.cache`; delete it after a TensorRT or driver change.
- **Modes are the contract's class modes** (`baked`, `text`; renamed from `set-classes`, `open-text` on 2026-12-20, the user's call): configs `configs/baked.txt`, `configs/text.txt`, folders `weight/sam3_{imgsz}_baked_{classes}`, `weight/sam3_{imgsz}_text`, manifest `source.mode`. Prompt-free is parked (user's call, 2026-12-20: not on the contract, no mode in `export.py`/`config.py`); its code is `research/prompt_free/` and imports `export.py`'s shared pieces, so keep `_VisionEncoder`, `export_onnx`, `onnx_to_fp16`, `free_memory`, `run_trtexec` importable.
- **Export settings live only in `configs/<mode>.txt`** (`[export]`, read by `config.py`): `export.py <config> [--set key=value] [--skip-trt] [--output-dir]` is the whole CLI; do not add flags back. Every build writes `manifest.json` (`config.manifest`); nothing else goes next to the engine (no nvinfer config).
- **`text` is split (`ovd/2`, 2026-12-21, the coordinator's call on the user's delegation; one-engine `text` was removed, git keeps it: commit `d897e54` and before).** `export_text` writes `text_encoder.engine`, `vit.engine` (batch 1..`max_batch`) and `head.engine` (rows 1..`max_rows`, an optimisation profile whose maximum sets the context memory: about 48 MiB per row, so keep `max_rows` as small as the cameras need; config keys `max_rows` 8, `opt_rows` 4). Time the head with `tools/bench_head.py <folder>` (context MiB and ms per row count); `tools/compare.py engines` runs a text folder (`--classes` = one row each) and still runs an old single-engine `vision_decoder.engine` file for comparison; `tools/check_split.py [--folder F]` checks the unsplit PyTorch forward against the split one and against the engines. Compact slots were tried and dropped (`research/NOTES.md` section 11); why split: section 12.
- There is deliberately no `num_queries` setting (`research/NOTES.md` section 3).
- Pruning only through `prune.py <config> --images DIR`: it ranks the 64 ViT sub-blocks for that config's classes and imgsz against the unpruned model's own detections, writes `prune = ...` into `<config>_pruned.txt` (never into the original) and builds it. Run end to end on 2026-12-21 (7 min at 20 images; 6 blocks = -6-8% ms, at most -0.01 AP, `research/NOTES.md` section 6): rank on 20+ images with the deployment's class mix and check the list against `tools/compare.py engines` before trusting it. There is no shipped prune list any more (`export.PRUNE_VIT` defaults to empty; the old list broke `dog`, `research/NOTES.md` section 6). Never cut DETR encoder or decoder blocks (scores collapse, nothing gained). Compare engines with `tools/compare.py engines` and report per object (score change of the same object, invented boxes), not only aggregates.
- Timings taken right after a series of builds are wrong on this laptop (the GPU throttles above ~75 C): let it cool first.
- `fix = true` (default, the user's call of 2026-12-19, `research/NOTES.md` section 7) = the two box patches + `VIT_WINDOW = "auto"` (the trained 24-window stretched to ceil(H / n), n = max(1, H // 24) per side, instead of padded; 24-padded below H 24) + `GLOBAL_ROPE = "one"` (positions 0..w-1 in every layer). `fix = false` = stock SAM3 (`set_fix(False)`: box patches off, window 24, `interp`), `_stock` folder suffix. Do not change these defaults or split the setting again without the user. **The fixes live only in `fix.py`**: the box patches (applied when `fix` is imported, which `export.py` does), the state `BOX_SIZE_FIX`/`VIT_WINDOW`/`GLOBAL_ROPE`, `set_fix(on)` and `apply_vit(backbone, Hp, Wp, device)` (window + RoPE of every ViT layer, called by `_VisionEncoder`). `export.py` only builds and exports the wrappers: it must not patch the model itself; a new fix goes into `fix.py`. Research scripts set the state on `fix`, never on `export` (an `E.VIT_WINDOW = ...` would be silently ignored): with `VIT_WINDOW = "24"` `apply_vit` leaves the windowed layers untouched, so scripts that set windows themselves (`research/window/patch_size.py` through `research/window/window_attn.py`) set `fix.VIT_WINDOW = "24"` right after the import. Engines built before 2026-12-19 are the old `24` + `interp`. Two versions of `fix.py` (or of a pre-2026-12-19 `export.py`) in one process stack their import-time box patches: compare old and new forwards in separate processes. And `VIT_WINDOW = "24"` / `set_fix(False)` leave the windowed layers as they are: in a process that already built a wrapper with another window, reset them first (`window_attn.set_windows(layers, 24, "interp", "pad")`), or the stale window is used.
- RoPE traps: a windowed layer's `precompute_positions(config, w)` squeezes positions into 0..24 (`x 24/w`), which wrecks windows smaller than 24 (AP 0.655 -> 0.283 at w10); windowed layers always get positions 0..w-1 (identical to the stock ones at w24). After `.half()` the position buffers are fp16, so recompute them in the buffer's dtype to stay bit-identical.
- **Fixes are judged against the stock 1008 model's own output** (the user's call, 2026-12-21; it replaces COCO val2017 as the reference of 2026-12-20): the goal of every imgsz != 1008 fix is the 1008 behaviour, since SAM3 is a general model, not a perfect COCO one. COCO GT only characterises the 1008 model itself (one baseline row). A reduced-size variant is reported against the 1008 detections of the same images and prompts: bias (mean/median signed edge, centre and size deltas), scatter (std, p90 of |delta|), IoU to the 1008 box, lost and invented objects, score change, by size bin; bias is what a fix can remove, scatter is the grid's limit.
- `imgsz` is trimmed down to a multiple of 14 with a warning. Do not tune constants on a few tests: a fix has to be grounded like the 71/72 grid below.

## Checks

There is no automated suite. From the repo root:
```bash
.venv/bin/python tools/bench.py --imgsz 420 --batch 1 2 4                                              # per-stage throughput; --engines A B: time engines, GPU cooled first
.venv/bin/python tools/compare.py engines weight/<reference>/sam3.engine [588:]weight/<changed>/sam3.engine [--n 300] [--boot 1000]   # AP, per object, paired CI
.venv/bin/python tools/vis.py weight/<reference>/sam3.engine weight/<changed>/sam3.engine --classes person --vis person --out output/<dir>   # where they differ
```
- Refactors of `export.py` or `fix.py`: compare the PyTorch forward of the old and new code on the same weights (bit-identical; the old code from `git worktree add output/ref HEAD`, run in its own process, see the trap above), then compare a rebuilt engine with the previous one with `tools/compare.py engines` (works across imgsz, `--boot` for a paired CI, `--classes/--cls` for multi-class engines; a plain rebuild of the same ONNX moves boxes and scores slightly, a forward change that is meant to be bit-identical must give identical AP). For the imgsz != 1008 fixes the reference is the stock 1008 model's output, not COCO labels (rule above).
- An engine change that reaches the I/O or the manifest is checked in deepstream-ovd (`../deepstream-ovd`, it owns the canonical `ovd/1` and `ovd/2`): its parser test and a short `run_baked.py`/`run_text.py` file run on the rebuilt folder.
- Prompt-free (parked): `research/prompt_free/export_prompt_free.py --help` must keep running after an `export.py` refactor (it imports the shared pieces); its engine, inference and COCO recall scripts are next to it.
- `tools/` and `research/` scripts import `export.py` (and some `test/`) by path and read `test/data/` and `test/bus.jpg`: run them from the repo root.

## Architecture

### Engine contract (what a refactor must not change)

Every mode keeps the I/O in the README; `config.manifest` writes `manifest.json` (export.py for every build, `tools/manifest.py` for older engines), and a change to the I/O changes the contract version. Traps:

- `pixel_values` is fp32 (fp16 inside); engines exported before 2026-11-12 took fp16 and give no detections in `nvinfer`.
- `baked` (`ovd/1`): `detections` is fp16, `cls_id = i // 200` is the class index, boxes are clamped to the frame; `masks` is fp16 and row i belongs to `detections` row i. `text` (`ovd/2`): `vit.engine` -> `fpn0-2`; `head.engine` takes `fpn0-2` per row plus fp16 `text_features [R,32,256]` and bool `text_mask [R,32]` and returns `detections [R,200,6]` (class column 0, the host sets it) and `masks [R,200,36,36]`; the head knows nothing about images, the host repeats the image features per row.

### `export.py`

SAM3 (`Sam3Model`/`Sam3Processor` from `transformers`) is decomposed into ONNX-traceable submodules (`_VisionEncoder`/`_VisionEncoderFull`, `_Decoder`/`_DecoderFull`) rather than exported directly, because the stock model hard-fails at any resolution other than 1008. `_VisionEncoder.__init__` sets each ViT layer's window and RoPE for the target grid (`fix.apply_vit`) and re-tiles the absolute position embedding before tracing: the resolution is fixed per engine, only the batch is dynamic.

- `_Head` holds the DETR encoder + decoder + heads over rows; `HeadWrapper` (`head.engine`, constant `fpn_pos`) and `BackboneWrapper` (`vit.engine`) are the text engines, `TextEncoderWrapper` is `text_encoder.engine`, and `DynamicVisionDecoderWrapper` (ViT + `_Head` over K slots, K = N classes) is what `Sam3Wrapper` uses and what `tools/check_split.py` compares against. A row with an all-false mask would softmax over nothing (NaN): it gets one dummy visible token and its score is zeroed afterwards.
- `Sam3Wrapper` (baked) bakes N classes as ONNX constants and calls `DynamicVisionDecoderWrapper` with them. The class slots fold into the batch axis: the ViT runs once, its outputs are repeated to `B*N` rows (row `b*N+i` = image b x class i), the DETR decoder runs once over all rows, then reshapes back to `[B, N*Q, ...]` (class-major). Decoder FLOPs and activation memory scale with N; there is no per-class graph unroll.
- Precision: TensorRT 11 is strongly typed, so the FP32 graph is exported and converted with `onnx_to_fp16` (outputs and text inputs become fp16, `pixel_values` stays fp32 with a `Cast` behind it because `nvinfer` only writes float32 images); `trtexec` gets `--stronglyTyped`. `research/NOTES.md` section 1.
- `config.write_manifest` writes `manifest.json` next to every engine.

### The two imgsz != 1008 box fixes

The checkpoint was trained at imgsz 1008 only: a 72 x 72 grid of 14 px cells. At another grid H the decoder boxes come out shifted toward the top-left and too small (width -10% at 420). `fix.py` puts the decoder back into the trained geometry with two monkey-patches applied at **module import time** (so every script that imports `fix`, or `export`, which imports it, gets them), both the identity at H = 72:

1. **Grid (centre).** `Sam3DetrDecoder._get_coords` returns `arange(0,H)/(H-1) * 71/72`.
2. **Size.** The w, h part of the sine embedding of each query's reference box (`Sam3SinePositionEmbedding.encode_boxes`) is given in cells / 72: `w x H/72`, `h x H/72`. Nothing is tuned. Switch: `fix.BOX_SIZE_FIX` for the size patch (research scripts turn it off to test their own variants); `set_fix(False)` also restores the stock grid.

Evidence and rejected variants: `research/NOTES.md` section 5. Read it before touching either patch.
