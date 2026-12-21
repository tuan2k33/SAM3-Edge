# SAM3-Edge

Real-time open-vocabulary detection and instance segmentation with [SAM3](https://github.com/facebookresearch/sam3) on TensorRT, for edge GPUs and multi-camera video.

`export.py` turns SAM3 into TensorRT engines (FP16, any square input size; it is trimmed to a multiple of 14), each with a `manifest.json` that follows the engine contract (`ovd/1` for `baked`, `ovd/2` for `text`).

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

`tools/manifest.py <config> [--set ...]` writes `manifest.json` for an engine built before it existed, without rebuilding.

## Engine contracts `ovd/1` and `ovd/2`

An engine folder holds the TensorRT engine(s) and `manifest.json`. What SAM3-Edge writes:

- **Input** `pixel_values`, fp32 `[B,3,S,S]`, RGB, resized straight to S x S (no letterbox), `(pixel - 127.5) / 127.5`; S is square and a multiple of 14.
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

**text.** The classes are a runtime input and the model is split in three engines: the ViT runs once per image (`vit.engine`), the DETR encoder, decoder and mask head run once per (image, class) row (`head.engine`), and a text encoder runs when the classes change. The host builds the rows, so each camera pays only for its own classes, and a class change re-encodes the text; no engine is rebuilt and no engine is reloaded. `max_rows` (config key, default 8) bounds the classes over the images of one batch and sets the head's activation memory. Why split, with the numbers: `research/NOTES.md` section 12.

```
export.py configs/text.txt   (once)
  -> text_encoder.engine   input_ids + attention_mask -> text_features + text_mask
  -> vit.engine            pixel_values -> fpn0, fpn1, fpn2
  -> head.engine           fpn0-2 + text_features + text_mask (rows) -> detections + masks
```

**Prompt-free** is research (`research/prompt_free/`, `research/NOTES.md` section 4). A class entry `label@file.pt` bakes a trained text embedding in place of a word: `export.py configs/baked.txt --set classes=object@output/prompt_free_learned/all_t8.pt` gives a one-slot `baked` engine that finds objects of any class. On COCO it matches the 80 true class names in recall (box R@0.5 (top 100) 0.75) at the speed of a one-class engine. `learn_prompt.py` trains the embedding. The older grid of points through the SAM3 tracker is parked.

**Speed knobs.** SAM3 was trained at 1008 only. The exporter rebuilds the position embeddings for the chosen `imgsz` and puts the decoder back into the trained 72 x 72 geometry (cell grid and box size), so boxes stay centred and the right size. The fixes are judged against the stock 1008 model's own output, not against COCO labels (SAM3 is a general model, not a perfect COCO one): the goal is the 1008 behaviour at a smaller size. Smaller is much faster (1008 -> 420 is about 2.9x) and loses small objects. Recommended sizes are 336, 672 (the default) and 1008: their grid (24, 48, 72 patches) is a whole number of the trained 24 x 24 ViT windows, so the ViT runs exactly as trained. Other sizes (multiples of 14, 280 at least) work through the stretched window below, 25-30% faster than the stock padding, but outside the trained window size. Pruning ViT sub-blocks buys more speed (16 blocks: about 20%), but which blocks can go depends on the classes: a list ranked on person/car/chair cost `person` 0.03 AP@0.5 at 420 and `dog` 0.25. So it is done per config: `python prune.py configs/baked.txt --images DIR` ranks the 64 sub-blocks on your images against the unpruned model's own detections (no labels needed), keeps those whose mean score drop stays under `--max-drop` (0.02) with no object lost or invented, writes them into `configs/baked_pruned.txt` and builds and times that engine (about 6 blocks: 6-8% faster for at most 0.01 AP@0.5 on person/dog/cat/car at 420; rank on 20+ images with your class mix). The ViT attends in 24 x 24-patch windows, and the stock model pads the grid (imgsz / 14) up to a multiple of 24 (so 700 cost as much as 1008's 72 x 72 grid). With `fix = true` (default) the window is stretched over the grid instead: one window for imgsz 336-658, 2 x 2 for 672-994, 3 x 3 of 24 at 1008, the padded 24-window below 336. 700: 204 -> 150 ms at the same accuracy; 420: 90 -> 67 ms (batch 4: 328 -> 215 ms), also at the same accuracy. `--set fix=false` exports stock SAM3 (no box patches either) for comparison.

Measurements, dead ends and the reasons behind these choices: [research/NOTES.md](research/NOTES.md).

## Layout

```
SAM3-Edge/
├── export.py        # SAM3 -> ONNX -> TensorRT from an export config, plus manifest.json
├── config.py        # reads the export configs, names the engine folder, fills in the manifest
├── fix.py           # the four imgsz != 1008 fixes (decoder box patches, ViT window, RoPE), switched by fix = true/false
├── configs/         # export configs: baked.txt, text.txt
├── prune.py         # find the ViT sub-blocks a config can do without, write <config>_pruned.txt, build it
├── tools/           # bench_head.py (head.engine memory and ms per row count), compare.py (engines on COCO val2017: AP, per-object diff, paired bootstrap), vis.py (diff panels), bench.py (TensorRT timing), manifest.py (manifest.json for an existing engine)
├── test/            # bus.jpg and the data symlink (COCO val2017 for tools/ and research/)
├── research/        # NOTES.md (what was tried and measured, and why) and the experiments behind it: box_fix/, window/, prune/, mask_fix/, profile/, prompt_free/
└── weight/, output/ # engines and outputs (not in git)
```

## Updates

**2026-12**
- Modes renamed to the class modes of the contract: `set-classes` -> `baked`, `open-text` -> `text` (configs `baked.txt`, `text.txt`; folders `sam3_{imgsz}_baked_{classes}`, `sam3_{imgsz}_text`). Rename existing engine folders and set `source.mode` in their `manifest.json`, or rerun `tools/manifest.py`.
- Every engine folder carries a `manifest.json` (contract `ovd/1`); `export.py` no longer writes `config_infer.txt` and `labels.txt`. The DeepStream pipelines moved out of this repository. Prompt-free is parked in `research/prompt_free/`.
- Dual-licensed Apache-2.0 OR MIT.
- Export settings live in `configs/<mode>.txt` (`export.py <config> [--set key=value]`) instead of command-line flags. `--prune` and its fixed list are gone: `prune.py` finds the sub-blocks to leave out for your classes and images.
- `tools/`: `compare.py` (engines on COCO val2017: AP, per object, paired bootstrap), `vis.py`, `bench.py`. Research notes in `research/NOTES.md`.
- `fix = true` (the default) holds all four imgsz != 1008 fixes: the two decoder box patches, the trained 24 x 24 ViT window stretched to cover the grid instead of padded (windows under 20 patches lose accuracy, so it never goes below 24), and RoPE positions one per patch in all 32 ViT layers. Re-export to get them; 420 `person` on COCO val2017: AP@0.5 0.664 -> 0.665, 90 -> 67 ms per frame (batch 4: 328 -> 215 ms). `fix = false` exports stock SAM3 for comparison.
- The mask head runs the prompt cross-attention of stock SAM3 that the exporter used to leave out: 420 `person` on COCO val2017, mask IoU 0.654 -> 0.675 on the same boxes. Re-export to get it.

**2026-11**
- One `export.py` for everything; every engine outputs detections and masks. `SAM3Fixed/` and `SAM3Open/` are gone.
- Boxes are the right size at any imgsz: the decoder is put back into its trained 72 x 72 geometry (grid and box size). `person` @420 on COCO val2017: AP@0.5 0.49 -> 0.65. Re-export to get it.
- Engines take an fp32 image (an fp16 input gave no detections in `nvinfer`); `imgsz` is trimmed down to a multiple of 14.
- Research moved to `research/`, MIT license.

**2026-10**
- Box-centre fix at imgsz != 1008 (decoder grid ends at the trained 71/72).

**2026-08**
- Input sizes other than 1008 (square, multiple of 14; not recommended below 280).
- Engines in one shared `weight/` folder.

**2026-06**
- First release, dynamic batch, score gated by the presence token.

## AI Disclosure

Parts of the code, the tests and the documentation in this repository were written with the help of an AI coding assistant (Claude Code), under the author's direction and review. The measurements quoted here come from runs on the author's machine.

## License

The code in this repository is dual-licensed under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. The presence-token score gate came from a contribution by IJLee0812. The repository contains no model weights: SAM3 and its checkpoints are Meta's and come under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE); TensorRT and CUDA are NVIDIA's and come under their own licenses.

This is a personal project, not affiliated with or endorsed by any company.
