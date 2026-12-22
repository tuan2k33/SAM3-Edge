@README.md

# CLAUDE.md

Docs, all English: `README.md` (users), `SPRINT.md` (state and plan), `research/NOTES.md` (the one research record: per direction what is worth trying, what was tried and dropped, the conclusion; read the matching section before touching precision, query count, prompt-free, pruning, the box fix, the ViT window or the masks). Do not add more Markdown files. A dropped direction gets a line in NOTES and its scripts are deleted; `research/` keeps only the scripts and CSVs a shipped decision rests on; reusable tools go to `tools/`. This repo only writes engines and `manifest.json`; it never imports from deepstream-ovd.

## Environment

- `.venv` (Python 3.14) is layered on the shared `~/.dev/venv` through `_base_env.pth` (torch, tensorrt, transformers, onnx, onnxconverter-common come from there; `.venv` adds ftfy, iopath, pybind11, pyyaml). Run everything with `.venv/bin/python`; install with `uv pip install --python .venv/bin/python ...`. One TensorRT (11) and one Python: never add a second.
- An engine only loads in the TensorRT version that built it: the ONNX is what travels, rebuild with `trtexec`. `run_trtexec` reuses `weight/timing.cache`; delete it after a TensorRT or driver change.
- `weight` is a symlink to `~/.dev/weights/SAM3-Edge` (ext4: export writes and `trtexec` reads ~1 GB files, slow through `/mnt/c`); deepstream-ovd reads it as `../SAM3-Edge/weight`.
- `test/data` is a symlink to the shared `~/.dev/data` (only add files). `coco/val2017.zip` is there; `coco128` and the pedestrian videos are not.
- 7 GB RAM, 4 GB GPU. Export traces the FP32 model on CPU (`device = cpu`) and converts the ONNX to FP16; the export process can be OOM-killed while `trtexec` runs (the child keeps going, check the engine). `--set trt_args="--memPoolSize=workspace:1536 --builderOptimizationLevel=1"` and `--skip-trt` help. Set `HF_HUB_OFFLINE=1` (load 20-36 min -> 15 s); scripts that want `HF_TOKEN` run with `HF_TOKEN=offline HF_HUB_OFFLINE=1`.
- Timings right after builds are wrong (the GPU throttles above ~75 C): let it cool.

## Rules

- **FP16 only**, engines and PyTorch tests alike (`model.half()`, pixel scaling in fp32). Never FP32 runs, never `torch.autocast` over FP32 weights (spills out of the GPU).
- **Modes** are the contract's class modes `baked` and `text`: configs `configs/<mode>.txt`, folders `weight/sam3_{imgsz}_baked_{classes}` and `weight/sam3_{imgsz}_text{K}`, manifest `source.mode`. Prompt-free = empty `classes` (`export.PROMPT_FREE`, `prompts/object.pt`); `research/prompt_free/` imports `_VisionEncoder`, `export_onnx`, `onnx_to_fp16`, `free_memory`, `run_trtexec` from `export.py`: keep them importable, and `research/prompt_free/export_prompt_free.py --help` running.
- **Export settings live only in `configs/<mode>.txt`** (read by `config.py`): `export.py <config> [--set key=value] [--skip-trt] [--output-dir]` is the whole CLI; no flags back. Every build writes `manifest.json` and nothing else next to the engine (`text` adds its `libovd_text.so`).
- **`text` (`ovd/2`) = K plugin slots**: `TextSam3Wrapper`, the baked graph with the class constants replaced by the `OvdExternalText` node (`slots = K`, folder `sam3_{imgsz}_text{K}`); the text encoder is built once into `weight/sam3_text_encoder/` and shared (manifest path `../sam3_text_encoder/text_encoder.engine`). No `num_queries` setting, no compact slots, no N classes in one slot without training (NOTES section 4).
- **Pruning only through `prune.py <config> --images DIR`** (writes `<config>_pruned.txt`, never the original). No shipped prune list. Never cut DETR encoder or decoder blocks. Rank on 20+ images with the deployment's class mix and check with `tools/compare.py engines`, per object, not only aggregates.
- **`fix = true` is the default** (box patches, stretched ViT window `VIT_WINDOW = "auto"`, `GLOBAL_ROPE = "interp"`, the stock step); `fix = false` = stock SAM3, `_stock` folder suffix. Do not change these defaults without the user. All patches live in `fix.py`; `export.py` never patches the model. Research scripts set state on `fix`, never on `export` (`E.VIT_WINDOW = ...` is silently ignored).
- **Fixes are judged against the stock 1008 model's own output**, not COCO labels: the goal is the 1008 behaviour at a smaller size. COCO GT only describes the 1008 model (one baseline row). Report a reduced-size variant against the 1008 detections of the same images and prompts: bias (mean/median signed edge, centre, size deltas), scatter (std, p90 |delta|), IoU to the 1008 box, lost and invented objects, score change, by size bin.
- **imgsz**: recommended 336 / 672 / 1008 (whole 24-windows); trimmed to a multiple of 14 with a warning. Do not tune constants on a few tests: a fix must be grounded in the trained 72-cell geometry and behave like stock at 1008: the same boxes and AP within noise, not bit for bit (every patch is the identity at 72: `fix = true` at 1008 gives the stock detections exactly, checked on 300 images).

## Traps

- Two versions of `fix.py` in one process stack their import-time box patches: compare old and new forwards in separate processes.
- `VIT_WINDOW = "24"` / `set_fix(False)` leave already-patched windowed layers as they are: in a process that built a wrapper with another window, reset them first (`window_attn.set_windows(layers, 24, "interp", "pad")`). Scripts that set windows themselves set `fix.VIT_WINDOW = "24"` right after the import.
- RoPE: global layers keep the stock step 24/H (`interp`); 4 wrong layers barely matter, 28 compound (NOTES section 1). A windowed layer's own `precompute_positions(config, w)` squeezes positions into 0..24, which wrecks windows under 24 (AP 0.655 -> 0.283 at w10); windowed layers always get positions 0..w-1. After `.half()` recompute position buffers in fp16 to stay bit-identical.
- Batch profile and VRAM: a baked engine's context memory grows with `max_batch` x classes (672, `max_batch` 16: 1.9 GB for one class, 2.5 GB for two). On a 4 GB GPU a DeepStream run with such an engine had one source deliver no frames and hang at EOS (twice); the same run with the `max_batch` 4 engine finishes with both sources. `configs/baked.txt` keeps `max_batch = 4`.
- Baked shells (`refit.py`): a shell is keyed by the template plus TensorRT version, GPU name, batch profile and `trt_args`; any `export.py` edit changes the template key and so rebuilds both. When a change leaves the traced graph bit-identical, move the cache folder to the new key instead of re-tracing (`export.template_key`). A shell that refits must be checked against a plain build with `tools/compare.py engines` (every score identical).
- `pixel_values` must stay fp32 (`nvinfer` only writes float32; an fp16 input gives no detections, no error). TensorRT 11 is strongly typed: the engine precision is the ONNX dtype.
- A text row with an all-false mask would softmax over nothing (NaN): it gets one dummy token and a zeroed score.
- `text` engines need the plugin loaded (ctypes `RTLD_GLOBAL`, before deserializing; trtexec `--staticPlugins`, added by `export_text`); export copies `output/plugin_build/libovd_text.so` into the folder. Plugin version 2 has a third output (`gen`, fp16 [1]) for the generation tag: engines from version 1 do not load, re-export them. `ovd_set_text` has one writer (the app's watcher thread) and waits for the run still reading the other buffer outside its lock, so `enqueue` never blocks on it. Running only the k slots in use (data-dependent rows) does not build on TensorRT 11.5. Check with `tools/check_text.py` (it also checks the tag), time with `tools/bench.py --plugin`.

## Checks

No automated suite. From the repo root:
```bash
.venv/bin/python tools/bench.py --imgsz 672 --batch 1 2 4                                    # per-stage throughput; --engines A B times engines
.venv/bin/python tools/compare.py engines weight/<reference>/sam3.engine weight/<changed>/sam3.engine [--n 300] [--boot 1000]   # per object, paired CI
.venv/bin/python tools/vis.py weight/<reference>/sam3.engine weight/<changed>/sam3.engine --classes person --vis person --out output/<dir>
```
- Refactors of `export.py` or `fix.py`: the PyTorch forward of old and new code on the same weights must be bit-identical (old code from `git worktree add output/ref HEAD`, own process), then a rebuilt engine against the previous one with `tools/compare.py engines` (a plain rebuild moves boxes and scores slightly; a forward meant to be bit-identical must give identical AP).
- An engine change that reaches the I/O or the manifest is checked in `../deepstream-ovd` (owner of the canonical `ovd/1`, `ovd/2`): its parser test and a short `run_baked.py` / `run_text.py` run.
- `tools/` and `research/` scripts import `export.py` by path and read `test/data/`, `test/bus.jpg`: run them from the repo root.

## Architecture

- `export.py` decomposes SAM3 (`transformers`) into ONNX-traceable pieces because the stock model fails at any size but 1008: `_VisionEncoder(Full)` (ViT + FPN; window and RoPE set by `fix.apply_vit`, position embedding re-tiled: size fixed per engine, batch dynamic), `_Head` (DETR encoder, decoder, heads over rows). `Sam3Wrapper` (baked) bakes the class embeddings as constants and folds class slots into the batch axis (row `b*N+i`, output class-major `[B, N*200, ...]`): ViT once, everything after it once per slot. `TextSam3Wrapper` (text) feeds the slots from the plugin; `TextEncoderWrapper` is the shared text encoder; `DynamicVisionDecoderWrapper` is the PyTorch reference.
- Baked template: `export_baked` traces `TemplateSam3Wrapper` (class features as graph inputs) once per `template_key` (imgsz, class count, fix state, prune, opset, torch/transformers versions, hash of `export.py` + `fix.py`) into `$XDG_CACHE_HOME/sam3-edge/baked/<key>/sam3.onnx` (FP16). Each class set then only encodes its text and `bake_text` appends the two tensors as initializers to a copy (an input with an initializer of the same name is a constant for TensorRT's parser): no trace, no FP16 pass. Same detections as the old constant export (`tools/compare.py`, 300 images, every score identical). Any edit to `export.py` invalidates the templates.
- Baked engines: `build_baked` runs `refit.py` in a child process (the builder needs the 7 GB without torch): `build` once per shell key into the template folder, then `refit` the class text into `weight/.../sam3.engine`.
- FP32 graph -> `onnx_to_fp16` (outputs and text inputs fp16, `pixel_values` fp32 with a `Cast`) -> `trtexec --stronglyTyped`.
- Box fixes (identity at 72): decoder grid `arange(H)/(H-1) * 71/72` and reference-box w, h `x H/72` before the sine embedding (`fix.BOX_SIZE_FIX`). Why and what was rejected: NOTES section 2.
