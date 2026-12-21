# SAM3-Edge

Real-time open-vocabulary detection and instance segmentation with [SAM3](https://github.com/facebookresearch/sam3) on TensorRT, for edge GPUs and multi-camera video.

`export.py` turns SAM3 into TensorRT engines (FP16, any input size `S` or `WxH`, each side trimmed to a multiple of 14), each with a `manifest.json` that follows the engine contract (`ovd/1` for `baked`, `ovd/2` for `text`).

**Tested on:** TensorRT 11.5, CUDA 13, Python 3.14, RTX 3050 Ti 4 GB, WSL2.

## Which mode do I want?

The modes are the class modes of the engine contract (below).

| | `baked` | `text` |
|---|---|---|
| Classes | baked into the engine at export | free text, supplied at runtime |
| How many | any number (cost grows with it) | up to `max_rows` (8) classes over all images of a batch, you pay only for the classes in use |
| Changing the classes | another engine (re-export) | encode the new text, no re-export ever |
| Engine folder | `weight/sam3_{imgsz}_baked_{classes}/` | `weight/sam3_{imgsz}_text/` |

## Quick start

```bash
pip install torch torchvision numpy opencv-python pillow transformers einops ftfy regex iopath onnx onnxconverter-common tensorrt   # in a venv; SAM3 ships inside transformers
python3 export.py configs/baked.txt --set classes=truck,car   # -> weight/sam3_672_baked_truck_car/
python3 export.py configs/text.txt                            # -> weight/sam3_672_text/   (once, ever)
```

Each mode has an export config in `configs/` (imgsz, fix, batch, classes or `max_rows`, `trt_args`, `prune`); `--set key=value` overrides a key for one run, `--skip-trt` writes only the ONNX. Also needed: TensorRT (`trtexec`) and CUDA. SAM3.1 (`sam3.1_multiplex.pt`) has a different architecture and is not supported.

The first `baked` export for a given size and class count traces the model into a template ONNX and builds a shell engine whose class text stays refittable, both cached under `~/.cache/sam3-edge/baked/` (about 1 GB each). Later class sets of the same count, batch profile and TensorRT only encode their text and refit those weights into a copy of the shell (`refit.py`): under a minute for the whole `export.py` run instead of 2-5 minutes, with the same detections and speed. A `trt_args` flag other than `--memPoolSize=workspace:` and `--builderOptimizationLevel=` falls back to a full `trtexec` build.

`tools/manifest.py <config> [--set ...]` writes `manifest.json` for an engine built before it existed, without rebuilding.

## Engine contracts `ovd/1` and `ovd/2`

An engine folder holds the TensorRT engine(s) and `manifest.json`. What SAM3-Edge writes:

- **Input** `pixel_values`, fp32 `[B,3,H,W]`, RGB, resized straight to W x H (no letterbox), `(pixel - 127.5) / 127.5`; W and H are multiples of 14 (manifest `input.width`, `input.height`, plus `size` when square).
- **Outputs** (`baked`) `detections` `[B,N,6]` = `x1 y1 x2 y2 score class` in input pixels, and `masks` `[B,N,36,36]` probabilities over the whole input.
- **`baked`**: `sam3.engine`, N = classes x 200, the class names in `manifest.json` `classes.labels`.
- **`text`** (`ovd/2`, split): `vit.engine` (`pixel_values` -> `fpn0`, `fpn1`, `fpn2`, once per image), `head.engine` (`fpn0-2` + `text_features` fp16 `[R,32,256]` + `text_mask` bool `[R,32]` -> `detections` `[R,200,6]` + `masks` `[R,200,36,36]`, R = rows 1..`max_rows`, one row per (image, class) pair, the class column is 0: the host sets it) and `text_encoder.engine` (tokenizer `facebook/sam3`, `input_ids` + `attention_mask` -> `text_features` + `text_mask`). The manifest has `backbone`, `head` and `classes.text_encoder` entries; the canonical definition is in [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd).
- **`source`** in the manifest records the exporter, the mode, the checkpoint, `fix` and the prune list.

The engines follow the engine contract (`ovd/1` baked, `ovd/2` text); to run them on cameras or files see [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd).

## How it works

**baked.** The text embeddings of the classes are ONNX constants, so the engine takes only an image and runs in `nvinfer` like any detector. The class slots fold into the batch axis: the ViT runs once per image, the DETR decoder and the mask head once per class.

```
export.py configs/baked.txt   (once per class set)
  -> weight/sam3_{imgsz}_baked_{classes}/sam3.engine        pixel_values -> detections + masks
```

**text.** The classes are a runtime input and the model is split in three engines: the ViT runs once per image (`vit.engine`), the DETR encoder, decoder and mask head run once per (image, class) row (`head.engine`), and a text encoder runs when the classes change. The host builds the rows, so each camera pays only for its own classes, and a class change re-encodes the text; no engine is rebuilt and no engine is reloaded. `max_rows` (config key, default 8) bounds the classes over the images of one batch and sets the head's activation memory. Why split, with the numbers: `research/NOTES.md` section 4.

```
export.py configs/text.txt   (once)
  -> text_encoder.engine   input_ids + attention_mask -> text_features + text_mask
  -> vit.engine            pixel_values -> fpn0, fpn1, fpn2
  -> head.engine           fpn0-2 + text_features + text_mask (rows) -> detections + masks
```

**Prompt-free.** An empty `classes` exports a one-slot `baked` engine with a learned 8-token embedding (`prompts/object.pt`, label `object`) that finds objects of any class at the speed of a one-class engine; it does not name the class. A class entry `label@file.pt` bakes any other learned embedding in place of a word.

**External text** (prototype): `--set classes=external:4` exports a `baked` engine whose 4 class slots are filled at runtime through the TensorRT plugin in `plugin/` (`ovd_set_text`): it runs in stock `nvinfer` at baked speed and the classes change without a rebuild or reload. The engine writes the generation of the text it read into the class column (`slot + 4 x generation`), so an app names each detection from the classes it was computed with; the plugin library is copied next to the engine and named in the manifest. Build the plugin with `cmake -S plugin -B output/plugin_build && cmake --build output/plugin_build` before the export; details in `research/NOTES.md` section 4.

### Input size

SAM3 was trained at 1008 only. `export.py` rebuilds the position embeddings for the chosen `imgsz` and puts the decoder back into the trained 72 x 72 geometry; the fixes aim at the stock 1008 model's behaviour at a smaller size. Smaller is much faster (1008 -> 420: about 2.9x) and loses small objects.

- **Recommended: 336, 672 (default), 1008.** Their grid (24, 48, 72 patches) is a whole number of the ViT's trained 24 x 24 windows, so the ViT runs exactly as trained.
- **Other sizes** (multiples of 14, at least 280) stretch the window over the grid instead of padding it, as stock SAM3 does: 25-30% faster (420: 88 -> 64 ms), but outside the trained window size.
- **Non-square** (`--set imgsz=1344x672`) works end to end, but accuracy follows the pixel count, not the aspect: a square input with the same pixels is as accurate on 16:9 video (952: AP 0.667 vs 0.648 for 1344x672) at about the same speed (298 vs 278 ms; NOTES section 1).
- `--set fix=false` exports stock SAM3 for comparison.

### Pruning

Which ViT sub-blocks can go depends on the classes, so it is done per config: `python prune.py configs/baked.txt --images DIR` ranks the 64 sub-blocks on your images against the unpruned model's own detections (no labels needed), writes the list into `configs/baked_pruned.txt` and builds that engine. About 6 blocks: 6-8% faster for at most 0.01 AP@0.5. Rank on 20+ images with your class mix.

Measurements, dead ends and the reasons behind these choices: [research/NOTES.md](research/NOTES.md).

## Layout

```
SAM3-Edge/
├── export.py        # SAM3 -> ONNX -> TensorRT from an export config, plus manifest.json
├── config.py        # reads the export configs, names the engine folder, fills in the manifest
├── refit.py         # baked shell engines: build once with refittable class text, refit per class set
├── fix.py           # the four imgsz != 1008 fixes (decoder box patches, ViT window, RoPE), switched by fix = true/false
├── configs/         # export configs: baked.txt, text.txt
├── prompts/         # object.pt, the learned prompt-free embedding
├── plugin/          # OvdExternalText TensorRT plugin (external text, prototype)
├── prune.py         # find the ViT sub-blocks a config can do without, write <config>_pruned.txt, build it
├── tools/           # compare.py (engines on COCO val2017, per object), vis.py, bench.py, bench_head.py, check_split.py, manifest.py
├── test/            # bus.jpg and the data symlink (COCO val2017 for tools/ and research/)
├── research/        # NOTES.md (what was tried, kept and dropped) and the scripts behind it
└── weight/, output/ # engines and outputs (not in git)
```

## Updates

**2026-12**
- Class modes `baked` and `text` (formerly `set-classes`, `open-text`); every engine folder carries a `manifest.json` (`ovd/1`, `ovd/2`).
- `text` is three engines: `vit.engine`, `head.engine`, `text_encoder.engine`.
- The DeepStream pipelines live in [deepstream-ovd](https://github.com/tuan2k33/deepstream-ovd).
- Export settings in `configs/<mode>.txt`; pruning per config with `prune.py`.
- `fix = true` (default) adds the stretched ViT window to the box fixes; at 1008 it gives stock SAM3's detections exactly. Re-export to get it.
- The mask head runs stock SAM3's prompt cross-attention.
- Default imgsz 672; recommended 336 / 672 / 1008.
- Empty `classes` = prompt-free engine.
- External-text prototype (`classes = external:K`, `plugin/`), with a generation tag in the class column.
- `baked` exports refit a cached shell engine instead of building one (under a minute per class set).
- Dual-licensed Apache-2.0 OR MIT.

**2026-11**
- One `export.py` for everything; every engine outputs detections and masks.
- Boxes are the right size at any imgsz (decoder back in its trained 72 x 72 geometry). Engines take an fp32 image.

**2026-10**
- Box-centre fix at imgsz != 1008.

**2026-08**
- Input sizes other than 1008; engines in one shared `weight/` folder.

**2026-06**
- First release, dynamic batch, score gated by the presence token.

## AI Disclosure

Parts of the code, the tests and the documentation in this repository were written with the help of an AI coding assistant (Claude Code), under the author's direction and review. The measurements quoted here come from runs on the author's machine.

## License

The code in this repository is dual-licensed under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. The presence-token score gate came from a contribution by IJLee0812. The repository contains no model weights: SAM3 and its checkpoints are Meta's and come under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE); TensorRT and CUDA are NVIDIA's and come under their own licenses.

This is a personal project, not affiliated with or endorsed by any company.
