# SAM3-Edge

Real-time open-vocabulary detection and instance segmentation with [SAM3](https://github.com/facebookresearch/sam3) on TensorRT, for edge GPUs and multi-camera video.

`export.py` turns SAM3 into TensorRT engines (FP16, any square input size; it is trimmed to a multiple of 14), each with a `manifest.json` that follows the engine contract `ovd/1`. The DeepStream pipelines that run them on cameras live in their own repository, **[deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd)** (they were `deepstream/` here until 2026-12-20).

**Tested on:** TensorRT 11.4 (engines rebuilt and measured on 11.5 in 2026-12), Python 3.14, CUDA 13 (RTX 3050 Ti 4 GB, WSL2); the engines run in deepstream-ovd on DeepStream 9.2 in the same environment.

## Which mode do I want?

The modes are the class modes of the contract.

| | `baked` | `text` |
|---|---|---|
| Classes | baked into the engine at export | free text, supplied at runtime |
| How many | any number (cost grows with it) | up to `k_max` (5) different classes per batch |
| Changing the classes | another engine (re-export) | encode the new text, no re-export ever |
| Engine folder | `weight/sam3_{imgsz}_baked_{classes}/` | `weight/sam3_{imgsz}_text/` |
| deepstream-ovd pipeline | `run_baked.py` | `run_text.py` (classes changed live) |

## Quick start

```bash
pip install torch torchvision numpy opencv-python pillow transformers einops ftfy regex iopath onnx onnxconverter-common tensorrt   # in a venv; SAM3 ships inside transformers
python3 export.py configs/baked.txt --set classes=truck,car   # -> weight/sam3_420_baked_truck_car/
python3 export.py configs/text.txt                            # -> weight/sam3_420_text/   (once, ever)
```

Each mode has an export config in `configs/` (imgsz, fix, batch, classes or class slots, `trt_args`, `prune`); `--set key=value` overrides a key for one run, `--skip-trt` writes only the ONNX. Also needed: TensorRT (`trtexec`) and CUDA. SAM3.1 (`sam3.1_multiplex.pt`) has a different architecture and is not supported. To run the engines on cameras or files, point [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd) at the `weight/` folder.

`tools/manifest.py <config> [--set ...]` writes `manifest.json` for an engine built before it existed, without rebuilding.

## Engine contract `ovd/1`

A model-neutral description of an open-vocabulary detection or segmentation engine, so that one pipeline can run any model exported to it. Its definition lives with the consumer, in the [deepstream-ovd README](https://github.com/tuan2k33/deepstream-ovd#engine-contract-ovd1). In short: an engine folder holds the TensorRT engine(s) and `manifest.json`; the image input is fp32 `[B,3,S,S]` RGB, resized straight to S x S, `(pixel - mean) * scale`; `detections` `[B,N,6]` = `x1 y1 x2 y2 score class` in input pixels; optional `masks` `[B,N,h,w]` probabilities over the whole input; `classes.mode` is `baked` (a fixed `labels` list) or `text` (extra `features`/`mask` inputs filled by a text-encoder engine).

What SAM3-Edge writes: `baked` engines have N = classes x 200 and 36 x 36 masks (`sam3.engine`); `text` is `vision_decoder.engine` + `text_encoder.engine` (tokenizer `facebook/sam3`, `k_max` 5, 32 tokens, 256 features), N = k_max x 200. `source` records the exporter, the mode, the checkpoint, `fix` and the prune list.

## How it works

**baked.** The text embeddings of the classes are ONNX constants, so the engine takes only an image and runs in `nvinfer` like any detector. The class slots fold into the batch axis: the ViT runs once per image, the DETR decoder and the mask head once per class.

```
export.py configs/baked.txt   (once per class set)
  -> weight/sam3_{imgsz}_baked_{classes}/sam3.engine        pixel_values -> detections + masks
```

**text.** The classes are a runtime input: a text-encoder engine (run when the classes change) and a vision-decoder engine (run on every frame) that takes the text features as extra inputs. A class change re-encodes the text; no engine is ever rebuilt.

```
export.py configs/text.txt   (once)
  -> text_encoder.engine      input_ids + attention_mask -> text_features + text_mask
  -> vision_decoder.engine    pixel_values + text_features + text_mask -> detections + masks
```

**Prompt-free** (class-less masks from a grid of points through the SAM3 tracker) is parked research: `research/prompt_free/`, measurements in `research/NOTES.md` section 6.

**Speed knobs.** SAM3 was trained at 1008 only. The exporter rebuilds the position embeddings for the chosen `imgsz` and puts the decoder back into the trained 72 x 72 geometry (cell grid and box size), so boxes stay centred and the right size. Smaller is much faster (1008 -> 420 is about 2.9x) and loses small objects: 420 and up is recommended, 280 is the minimum. Pruning ViT sub-blocks buys more speed (16 blocks: about 20%), but which blocks can go depends on the classes: a list ranked on person/car/chair cost `person` 0.03 AP@0.5 at 420 and `dog` 0.25. So it is done per config: `python prune.py configs/baked.txt --images DIR` ranks the 64 sub-blocks on your images against the unpruned model's own detections (no labels needed), keeps those whose mean score drop stays under `--max-drop` (0.02) with no object lost or invented, writes them into `configs/baked_pruned.txt` and builds and times that engine (written, not yet run end to end). The ViT attends in 24 x 24-patch windows, and the stock model pads the grid (imgsz / 14) up to a multiple of 24 (so 700 cost as much as 1008's 72 x 72 grid). With `fix = true` (default) the window is stretched over the grid instead: one window for imgsz 336-658, 2 x 2 for 672-994, 3 x 3 of 24 at 1008, the padded 24-window below 336. 700: 204 -> 150 ms at the same accuracy; 420: 90 -> 67 ms (batch 4: 328 -> 215 ms), also at the same accuracy. `--set fix=false` exports stock SAM3 (no box patches either) for comparison.

Measurements, dead ends and the reasons behind these choices: [research/NOTES.md](research/NOTES.md).

## Layout

```
SAM3-Edge/
├── export.py        # SAM3 -> ONNX -> TensorRT from an export config, plus manifest.json
├── config.py        # reads the export configs, names the engine folder, fills in the manifest
├── fix.py           # the four imgsz != 1008 fixes (decoder box patches, ViT window, RoPE), switched by fix = true/false
├── configs/         # export configs: baked.txt, text.txt
├── prune.py         # find the ViT sub-blocks a config can do without, write <config>_pruned.txt, build it
├── tools/           # compare.py (engines on COCO val2017: AP, per-object diff, paired bootstrap), vis.py (diff panels), bench.py (TensorRT timing), manifest.py (manifest.json for an existing engine)
├── test/            # golden check of an engine
├── research/        # NOTES.md (what was tried and measured, and why) and the experiments behind it: box_fix/, window/, prune/, mask_fix/, profile/, prompt_free/
└── weight/, output/ # engines and outputs (not in git)
```

## Updates

**2026-12**
- Modes renamed to the class modes of the contract: `set-classes` -> `baked`, `open-text` -> `text` (configs `baked.txt`, `text.txt`; folders `sam3_{imgsz}_baked_{classes}`, `sam3_{imgsz}_text`). Rename existing engine folders and set `source.mode` in their `manifest.json`, or rerun `tools/manifest.py`.
- The DeepStream pipelines moved to [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd), which reads only `manifest.json` (contract `ovd/1`); `export.py` no longer writes `config_infer.txt` and `labels.txt`. Prompt-free is parked in `research/prompt_free/`.
- Dual-licensed Apache-2.0 OR MIT.
- Export settings live in `configs/<mode>.txt` (`export.py <config> [--set key=value]`) instead of command-line flags; the pipelines read the engine's imgsz from them (`[model] export = ...`). `--prune` and its fixed list are gone: `prune.py` finds the sub-blocks to leave out for your classes and images.
- `tools/`: `compare.py` (engines on COCO val2017: AP, per object, paired bootstrap), `vis.py`, `bench.py`. Research notes in `research/NOTES.md`.
- `fix = true` (the default) holds all four imgsz != 1008 fixes: the two decoder box patches, the trained 24 x 24 ViT window stretched to cover the grid instead of padded (windows under 20 patches lose accuracy, so it never goes below 24), and RoPE positions one per patch in all 32 ViT layers. Re-export to get them; 420 `person` on COCO val2017: AP@0.5 0.664 -> 0.665, 90 -> 67 ms per frame (batch 4: 328 -> 215 ms). `fix = false` exports stock SAM3 for comparison.
- Masks: the DeepStream parser resamples each mask over its exact box (it used to cut whole 36 x 36 cells and stretch them, which shrank every mask), and the mask head runs the prompt cross-attention of stock SAM3 that the exporter used to leave out. 420 `person` on COCO val2017: mask IoU 0.545 -> 0.675, boxes unchanged. Re-export to get the cross-attention (the parser is deepstream-ovd's now). The parser builds with C++17.


**2026-11**
- One `export.py` for everything (`--mode set-classes | open-text | prompt-free`); every engine outputs detections and masks. `SAM3Fixed/` and `SAM3Open/` are gone.
- New mode `prompt-free`: class-less masks from a grid of points through the SAM3 tracker (COCO val2017 recall 0.62 at imgsz 420).
- Boxes are the right size at any imgsz: the decoder is put back into its trained 72 x 72 geometry (grid and box size). `person` @420 on COCO val2017: AP@0.5 0.49 -> 0.65. Re-export to get it.
- `--prune`: 16 ViT sub-blocks left out, 20% faster, slightly lower precision and recall (off by default).
- Runs on DeepStream 9 + TensorRT 11 + Python 3.14 (`deepstream/trt11/setup.sh`, no sudo). Engines take an fp32 image again (fp16 input gave no detections in `nvinfer`).
- Fixed: open-text labels with different prompts per camera (`K_MAX` is now shared by all cameras), the set-classes prompt hot-swap.
- `--imgsz` is trimmed down to a multiple of 14. Docs merged into `deepstream/GUIDE.md` and `docs/NOTES.md` (now `research/NOTES.md`), research moved to `research/`, MIT license.

**2026-10**
- Box-centre fix at imgsz != 1008 (decoder grid ends at the trained 71/72).
- open-text: a class list per camera (`--k-max`). Configurable `imgsz` in the pipelines.

**2026-08**
- Input sizes other than 1008 (square, multiple of 14; not recommended below 280).
- Engines in one shared `weight/` folder. Prompts can be changed while the pipeline runs.

**2026-06**
- First release, dynamic batch, score gated by the presence token.

## AI Disclosure

Parts of the code, the tests and the documentation in this repository were written with the help of an AI coding assistant (Claude Code), under the author's direction and review. The measurements quoted here come from runs on the author's machine.

## License

The code in this repository is dual-licensed under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. The presence-token score gate came from a contribution by IJLee0812. The repository contains no model weights: SAM3 and its checkpoints are Meta's and come under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE); TensorRT and CUDA are NVIDIA's and come under their own licenses.

This is a personal project, not affiliated with or endorsed by any company.
