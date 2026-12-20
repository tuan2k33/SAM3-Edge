@README.md

# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

Docs, all English: `README.md` (users), `deepstream/GUIDE.md` (running the pipelines, config fields), `research/NOTES.md` (the one research record: what was tried and measured, and why, one section per direction opening with its verdict; read the matching section before changing precision, the DeepStream setup, the query count, prompt-free, pruning, the box fix, the ViT window or the masks). Do not add more Markdown files: extend these. A dropped direction gets a line in NOTES section 11 and its scripts are deleted; `research/` keeps only what a shipped decision rests on, by topic (`box_fix/`, `window/`, `prune/`, `mask_fix/`, `profile/`); reusable tools go to `tools/`.

## Environment

- `.venv` (Python 3.14) is layered on the shared `~/.dev/venv` through `_base_env.pth`: torch, tensorrt, transformers, onnx, onnxconverter-common come from the shared env; `.venv` itself adds ftfy, iopath, pybind11, pyyaml and the rebuilt `pyservicemaker`. Run everything with `.venv/bin/python` (a plain `python3` is the shared env, which has no `pyservicemaker`). Exception: `test/rtsp_serve.py` runs on `/usr/bin/python3` (system `libgstrtspserver` through ctypes).
- No `requirements.txt` yet. Install into the project with `uv pip install --python .venv/bin/python ...`.
- DeepStream 9.2 lives in `~/.dev/deepstream` (`$SAM3_DS_HOME` overrides), rebuilt for TensorRT 11 + `.venv` by `deepstream/trt11/setup.sh`; `source deepstream/env_local.sh` in every shell that runs a pipeline. `deepstream/libnvdsinfer_sam3.so` is built by `setup.sh` and is not in git.
- An engine only loads in the TensorRT version that built it (11.4 engines do not load in 11.5): the ONNX is what travels, rebuild with `trtexec` from it. `gpu-id` in DeepStream configs stays `0`; pick the GPU with `CUDA_VISIBLE_DEVICES=N`.
- `test/data` is a symlink to the shared `~/.dev/data` (only add files there). It was wiped on 2026-11-28: `coco/val2017.zip` is back, `coco128` and the pedestrian videos are not.

## Rules

- **One environment:** TensorRT 11 and the project's `.venv` (Python 3.14) for everything, DeepStream included. Never add a second TensorRT or Python for DeepStream: the user rejected that.
- **FP16 only**, engines and PyTorch tests alike (`model.half()`, pixel scaling in fp32). Never FP32, never `torch.autocast` over FP32 weights (spills out of the 4 GB GPU). BF16 was tried and dropped (`research/NOTES.md` section 2). The export itself traces the FP32 model on CPU (`device = cpu` in the configs, 3.4 GB does not fit the GPU) and converts the ONNX to FP16.
- Research scripts that require `HF_TOKEN` run from the local cache with `HF_TOKEN=offline HF_HUB_OFFLINE=1`; never read `.env`.
- Set `HF_HUB_OFFLINE=1` when exporting from the local HF cache (`[Load]` 20-36 min -> ~15 s). The machine has 7 GB RAM: the export process can be OOM-killed while `trtexec` runs (the child keeps going, check `sam3.engine`); `--set trt_args="--memPoolSize=workspace:1536 --builderOptimizationLevel=1"` and `--skip-trt` (ONNX only) help.
- `run_trtexec` reuses `weight/timing.cache`; delete it after a TensorRT or driver change.
- After a prompt swap, tracks from before it keep their old class number for a few seconds: accepted by the user, do not add code for it.
- **Export settings live only in `configs/<mode>.txt`** (`[export]`, read by `config.py`): `export.py <config> [--set key=value] [--skip-trt] [--output-dir]` is the whole CLI; do not add flags back. imgsz is never set in a pipeline config: `[model] export = ../configs/<mode>.txt` points at the export config, the pipelines take imgsz, `k_max` and `max_batch` from it (`sam3open_text.K_MAX`/`MAX_SOURCES` are overwritten at start) and refuse an engine whose input size differs. spec_cache builds a missing union engine with the same export config and `--set classes=<union>`.
- There is deliberately no `num_queries` setting (`research/NOTES.md` section 5).
- Pruning only through `prune.py <config> --images DIR`: it ranks the 64 ViT sub-blocks for that config's classes and imgsz against the unpruned model's own detections, writes `prune = ...` into `<config>_pruned.txt` (never into the original) and builds it. It has not been run end to end yet (the first test was stopped during the ranking, about 1 min per sub-block at 50 images): check its output against `tools/compare.py engines` before trusting a list. There is no shipped prune list any more (`export.PRUNE_VIT` defaults to empty; the old list broke `dog`, `research/NOTES.md` section 8). Never cut DETR encoder or decoder blocks (scores collapse, nothing gained). Compare engines with `tools/compare.py engines` and report per object (score change of the same object, invented boxes), not only aggregates.
- Timings taken right after a series of builds are wrong on this laptop (the GPU throttles above ~75 C): let it cool first.
- `fix = true` (default, the user's call of 2026-12-19, `research/NOTES.md` section 10) = the two box patches + `VIT_WINDOW = "auto"` (the trained 24-window stretched to ceil(H / n), n = max(1, H // 24) per side, instead of padded; 24-padded below H 24) + `GLOBAL_ROPE = "one"` (positions 0..w-1 in every layer). `fix = false` = stock SAM3 (`set_fix(False)`: box patches off, window 24, `interp`), `_stock` folder suffix. Do not change these defaults or split the setting again without the user. **The fixes live only in `fix.py`**: the box patches (applied when `fix` is imported, which `export.py` does), the state `BOX_SIZE_FIX`/`VIT_WINDOW`/`GLOBAL_ROPE`, `set_fix(on)` and `apply_vit(backbone, Hp, Wp, device)` (window + RoPE of every ViT layer, called by `_VisionEncoder`). `export.py` only builds and exports the wrappers: it must not patch the model itself; a new fix goes into `fix.py`. Research scripts set the state on `fix`, never on `export` (an `E.VIT_WINDOW = ...` would be silently ignored): with `VIT_WINDOW = "24"` `apply_vit` leaves the windowed layers untouched, so scripts that set windows themselves (`research/window/patch_size.py` through `research/window/window_attn.py`) set `fix.VIT_WINDOW = "24"` right after the import. Engines built before 2026-12-19 are the old `24` + `interp`. Two versions of `fix.py` (or of a pre-2026-12-19 `export.py`) in one process stack their import-time box patches: compare old and new forwards in separate processes. And `VIT_WINDOW = "24"` / `set_fix(False)` leave the windowed layers as they are: in a process that already built a wrapper with another window, reset them first (`window_attn.set_windows(layers, 24, "interp", "pad")`), or the stale window is used.
- RoPE traps: a windowed layer's `precompute_positions(config, w)` squeezes positions into 0..24 (`x 24/w`), which wrecks windows smaller than 24 (AP 0.655 -> 0.283 at w10); windowed layers always get positions 0..w-1 (identical to the stock ones at w24). After `.half()` the position buffers are fp16, so recompute them in the buffer's dtype to stay bit-identical.
- `imgsz` is trimmed down to a multiple of 14 with a warning (`config.read`, so export and pipelines agree). Do not tune constants on a few tests: a fix has to be grounded like the 71/72 grid below.

## Checks

There is no automated suite. From the repo root:
```bash
VAL2017_ZIP=test/data/coco/val2017.zip .venv/bin/python test/golden.py check weight/<folder>/sam3.engine 420 test/golden/person_420.npz   # a rebuilt set-classes `person` engine
g++ -std=c++17 -I deepstream/test deepstream/test/test_parser.cpp -o deepstream/test/test_parser && deepstream/test/test_parser   # parser logic, no DeepStream needed; delete the binary after
.venv/bin/python test/infer_prompt_free.py weight/sam3_420_prompt-free/sam3.engine 420 test/bus.jpg output/bus_pf.jpg [--min-area 0.003] [--max-area 1.0]
cd test && ../.venv/bin/python eval_prompt_free.py ../weight/sam3_420_prompt-free/sam3.engine 420 200   # COCO recall, needs data/coco
.venv/bin/python tools/bench.py --imgsz 420 --batch 1 2 4                                              # per-stage throughput; --engines A B: time engines, GPU cooled first
.venv/bin/python tools/compare.py engines weight/<reference>/sam3.engine [588:]weight/<changed>/sam3.engine [--n 300] [--boot 1000]   # AP, per object, paired CI
.venv/bin/python tools/vis.py weight/<reference>/sam3.engine weight/<changed>/sam3.engine --classes person --vis person --out output/<dir>   # where they differ
```
- `golden.py check` asserts every golden image is present: it needs `$VAL2017_ZIP` (the default path points to a project that no longer exists) and `test/data/coco128` (currently missing). `save` writes a new golden from an engine you trust. It fails (exit 1) if a golden box (score >= 0.5) is lost (IoU < 0.7 or score drift > 0.25), the median IoU falls under 0.98 or the p95 score drift passes 0.05; a plain rebuild of the same ONNX gives min IoU 0.82, median 0.996, p95 drift 0.019.
- Refactors of `export.py` or `fix.py`: compare the PyTorch forward of the old and new code on the same weights (bit-identical; the old code from `git worktree add output/ref HEAD`, run in its own process, see the trap above), then `golden.py check` on a rebuilt engine. `test/golden/person_420.npz` still comes from a pre-2026-12-19 engine (window 24, global `interp`): regenerate it (`save`) from the re-exported 420 engine once `test/data/coco128` is back (check and save both need those 8 images to match). The golden only covers the defaults; an engine with other window/RoPE settings or `--no-fix` is compared with `tools/compare.py engines` (works across imgsz, `--boot` for a paired CI, `--classes/--cls` for multi-class engines). A change to either box patch needs a new `test/golden/person_420.npz`.
- `deepstream/test/nvdsinfer_custom_impl.h` is a minimal stand-in for DeepStream's header, only for `test_parser.cpp`; the real plugin always builds against DeepStream's own headers.
- The DeepStream side is checked by running the pipelines (file or fake-RTSP sources via `test/rtsp_serve.py`, `rtspt://` URLs) and looking at the detections and the output video.
- `tools/` and `research/` scripts import `export.py` (and some `test/`) by path and read `test/data/` and `test/bus.jpg`: run them from the repo root.

## Architecture

### Engine contract (what a refactor must not change)

Every mode keeps the I/O of the contract `ovd/1` (README) so the DeepStream side and the Python runtimes do not care which one built the engine. `config.manifest` writes it into `manifest.json` (export.py for every build, `tools/manifest.py` for older engines); a change to the I/O changes the contract version. SAM3 specifics:

- **Input** `pixel_values` fp32 `[B,3,S,S]` (fp16 inside; engines exported before 2026-11-12 took fp16 and give no detections in DeepStream), RGB, resized straight to S x S (no letterbox), `(x - 127.5) / 127.5` (nvinfer: `net-scale-factor=1/127.5`, `offsets=127.5`). S is square and a multiple of 14.
- **Output** `detections` fp16 `[B,N,6]` = `x1 y1 x2 y2 score cls_id`, in pixels of the S x S input (the parser rescales). N = classes x 200 (set-classes), K_MAX x 200 (open-text) or 3 x points (prompt-free); `cls_id = i // 200` is the class slot. Boxes are clamped to the frame.
- **Output** `masks` fp16 `[B,N,Hm,Wm]`, probabilities in [0,1], row i belongs to `detections` row i (36 x 36 for set-classes and open-text, `S / 14 * 4` for prompt-free). `open-text` also takes fp16 `text_features [B,K,32,256]` and a bool `text_mask [B,K,32]`.

### `export.py`

SAM3 (`Sam3Model`/`Sam3Processor` from `transformers`) is decomposed into ONNX-traceable submodules (`_VisionEncoder`/`_VisionEncoderFull`, `_Decoder`/`_DecoderFull`) rather than exported directly, because the stock model hard-fails at any resolution other than 1008. `_VisionEncoder.__init__` sets each ViT layer's window and RoPE for the target grid (`fix.apply_vit`) and re-tiles the absolute position embedding before tracing: the resolution is fixed per engine, only the batch is dynamic.

- `DynamicVisionDecoderWrapper` (open-text) takes text features as inputs; `TextEncoderWrapper` is the separate `text_encoder.engine`. A text slot with an all-false mask would softmax over nothing (NaN): it gets one dummy visible token and its score is zeroed afterwards.
- `Sam3Wrapper` (set-classes) bakes N classes as ONNX constants and calls `DynamicVisionDecoderWrapper` with them. The class slots fold into the batch axis: the ViT runs once, its outputs are repeated to `B*N` rows (row `b*N+i` = image b x class i), the DETR decoder runs once over all rows, then reshapes back to `[B, N*Q, ...]` (class-major). Decoder FLOPs and activation memory scale with N; there is no per-class graph unroll.
- `PromptFreeWrapper`: the detector's ViT + the SAM3 tracker's neck / prompt encoder / mask decoder (`tracker_model`/`tracker_neck`, which `Sam3Model` drops; loaded with `Sam3TrackerModel.from_pretrained`). The point embeddings of the fixed grid (`--grid-stride`) are constants; all 3 masks of every point are returned at the decoder's resolution (keeping only the best one at 36 x 36 dropped recall 0.62 -> 0.35 at the same latency). Box = extent of the mask, score = predicted IoU, cls_id 0. Batch 1 static, no DeepStream pipeline, no golden. The raw output must be post-processed on the host (`test/infer_prompt_free.py: postprocess`, also imported by `eval_prompt_free.py` and `research/prompt_free_levers.py`); do not filter on score. Measurements: `research/NOTES.md` section 6.
- Precision: TensorRT 11 is strongly typed, so the FP32 graph is exported and converted with `onnx_to_fp16` (outputs and text inputs become fp16, `pixel_values` stays fp32 with a `Cast` behind it because `nvinfer` only writes float32 images); `trtexec` gets `--stronglyTyped`. `research/NOTES.md` section 1.
- `generate_ds_config` writes the `config_infer.txt` + `labels.txt` next to a set-classes engine (used by `deepstream/` here); `config.write_manifest` writes `manifest.json` next to every engine (used by deepstream-ovd).

### The two imgsz != 1008 box fixes

The checkpoint was trained at imgsz 1008 only: a 72 x 72 grid of 14 px cells. At another grid H the decoder boxes come out shifted toward the top-left and too small (width -10% at 420). `fix.py` puts the decoder back into the trained geometry with two monkey-patches applied at **module import time** (so every script that imports `fix`, or `export`, which imports it, gets them), both the identity at H = 72:

1. **Grid (centre).** `Sam3DetrDecoder._get_coords` returns `arange(0,H)/(H-1) * 71/72`.
2. **Size.** The w, h part of the sine embedding of each query's reference box (`Sam3SinePositionEmbedding.encode_boxes`) is given in cells / 72: `w x H/72`, `h x H/72`. Nothing is tuned. Switch: `fix.BOX_SIZE_FIX` for the size patch (research scripts turn it off to test their own variants); `set_fix(False)` also restores the stock grid.

Evidence and rejected variants: `research/NOTES.md` section 7. Read it before touching either patch.

### set-classes in DeepStream: one union engine, hot-swapped

`deepstream/spec_cache.py` computes the sorted union of every camera's classes and returns (or builds, by running `export.py` with `sys.executable`) the engine `weight/sam3_{imgsz}_set-classes_{sorted-union}/`. `PerCameraFilter` in `ds9_set_classes.py` filters detections back per camera by `cls_id`. A watcher thread polls `config_set_classes.txt`, recomputes the union and calls `nvinfer.set({"config-file-path": ...})`: that property is live-swappable as long as the input resolution is unchanged.

### open-text in DeepStream: prompt injection

`vision_decoder.engine` takes `pixel_values` (handled by `nvinfer` as the image) plus `text_features`/`text_mask`, which are non-image input layers filled by `NvDsInferInitializeInputLayers` in `deepstream/nvdsparsebbox_sam3.cpp`: a fixed symbol `nvinfer` looks up via `dlsym` (a custom name is silently never called). It copies two snapshot files written by `deepstream/sam3open_text.py` (which runs `text_encoder.engine` directly through TensorRT in Python):
```
/dev/shm/sam3open_text_features.bin   MAX_SOURCES x K_MAX x 32 x 256  float16 (the engine's dtype: bytes copied as they are)
/dev/shm/sam3open_text_mask.bin       MAX_SOURCES x K_MAX x 32        uint8   (TRT reports BOOL; DeepStream maps it to UINT8)
```
Every batch row holds the same slots: slot k = the k-th class of the union of all cameras' classes (at most `K_MAX` = `k_max` of the export config, 5). Per-camera rows do not work because `nvstreammux` does not keep camera b in batch row b (fixed 2026-11-12). The function runs once per `nvinfer` context (re)load, not per frame, so a prompt change = rewrite the snapshot, then `nvinfer.set({"config-file-path": <SAME path>})` to reload the context; no engine rebuild ever. `NvDsInferParseSam3OpenDet` reads `detections` as float32 or float16 by the layer's dtype and runs NMS only within the same slot; `PromptLabeler` in `ds9_open_text.py` labels a detection with the union's class name if that camera asked for it and hides it otherwise (no fixed `labels.txt`). `MAX_SOURCES` = 4 matches the engine's max profile batch (`--max-batch`). The engine's K may be smaller than the snapshot's `K_MAX`: the plugin takes the slot size from the layer dims and re-strides the rows.
