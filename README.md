# SAM3-Edge

Real-time open-vocabulary detection and instance segmentation on multi-camera RTSP streams with [SAM3](https://github.com/facebookresearch/sam3), TensorRT and NVIDIA DeepStream.

`export.py` turns SAM3 into TensorRT engines (FP16, any square input size; it is trimmed to a multiple of 14); `deepstream/` runs them on cameras and writes annotated video.

**Tested on:** DeepStream 9.2 + pyservicemaker, TensorRT 11.4 (engines rebuilt and measured on 11.5 in 2026-12), Python 3.14, CUDA 13, in one environment (RTX 3050 Ti 4 GB, WSL2). Both pipelines run on this stack, on file and RTSP sources, with prompts changed while running. DeepStream 9.2 is released for TensorRT 10.16 + Python 3.12: `deepstream/trt11/setup.sh` rebuilds the parts of it that depend on those versions (no sudo).

## Which mode do I want?

| | `set-classes` | `open-text` | `prompt-free` |
|---|---|---|---|
| Prompt | baked into the engine at export | free text, supplied at runtime | none: the tracker segments everything from a grid of points |
| Classes | any number (cost grows with it) | up to `K_MAX` (5) different classes over all cameras | class-less masks |
| Changing the prompt | another engine (re-export, or hot-swap to one already built) | edit the config, no re-export ever | n/a |
| DeepStream pipeline | `ds9_set_classes.py` | `ds9_open_text.py` | none yet (batch 1, post-process on the host) |

## Quick start

```bash
pip install torch torchvision numpy opencv-python pillow transformers einops ftfy regex iopath onnx onnxconverter-common tensorrt   # in a venv; SAM3 ships inside transformers
python3 export.py configs/set_classes.txt --set classes=truck,car   # -> weight/sam3_420_set-classes_truck_car/
python3 export.py configs/open_text.txt                              # -> weight/sam3_420_open-text/   (once, ever)
python3 export.py configs/prompt_free.txt                            # -> weight/sam3_420_prompt-free/

bash deepstream/trt11/setup.sh && source deepstream/env_local.sh       # DeepStream 9.2 for TensorRT 11 + this Python, once
cd deepstream && ../.venv/bin/python ds9_set_classes.py                # or ds9_open_text.py; edit the config file first
```

Each mode has an export config in `configs/` (imgsz, fix, batch, classes or class slots, `trt_args`, `prune`); `--set key=value` overrides a key for one run, `--skip-trt` writes only the ONNX. The pipelines point at these configs and take the engine's imgsz from them. Also needed: TensorRT (`trtexec`), CUDA, `ffmpeg`. SAM3.1 (`sam3.1_multiplex.pt`) has a different architecture and is not supported. Configs, a stock DeepStream install, hot-swapping prompts and testing without cameras: **[deepstream/GUIDE.md](deepstream/GUIDE.md)**.

Every engine follows the engine contract `ovd/1` below and its folder holds a `manifest.json` that fills it in (written by `export.py`; `tools/manifest.py <config> [--set ...]` writes one for an engine built before it existed, without rebuilding).

## Engine contract `ovd/1`

A model-neutral description of an open-vocabulary detection or segmentation engine, so that one DeepStream pipeline can run any model exported to it (SAM3 here; Grounding DINO, YOLOE and others can be exported to the same contract). An engine folder holds the TensorRT engine(s) and `manifest.json`:

```json
{
  "contract": "ovd/1",
  "model": "sam3",
  "engine": "sam3.engine",
  "input": {"name": "pixel_values", "size": 420, "color": "RGB", "resize": "stretch", "mean": 127.5, "scale": 0.00784313725490196},
  "outputs": {"detections": "detections", "masks": "masks"},
  "max_batch": 16,
  "classes": {"mode": "baked", "labels": ["car", "truck"]},
  "source": {"exporter": "SAM3-Edge export.py", "mode": "set-classes", "checkpoint": "facebook/sam3", "fix": true, "prune": []}
}
```

| Field | Meaning |
|---|---|
| `contract` | `ovd/1` |
| `model` | free name of the model family (`sam3`, ...) |
| `engine` | the engine that runs on images, relative to the folder |
| `input` | the image input: tensor `name`, fp32 `[B,3,size,size]` (square), `color` `RGB`, `resize` `stretch` (plain resize to size x size, no letterbox), value fed = `(pixel - mean) * scale` on 0-255 pixels (nvinfer: `net-scale-factor = scale`, `offsets = mean`) |
| `outputs.detections` | `[B,N,6]` fp16 or fp32 = `x1 y1 x2 y2 score class`, in pixels of the size x size input, clamped to it; `class` is the class slot (index into `labels`, or the text slot); a row with score 0 is empty |
| `outputs.masks` | optional, `[B,N,h,w]` fp16 or fp32 probabilities in [0,1]; row i belongs to detection row i and covers the whole input image (not the box) |
| `max_batch` | largest batch of the engine's profile (cameras per `nvinfer`) |
| `classes.mode` | `baked`, `text` or `none` |
| `classes.labels` | `baked`: the class names, in slot order |
| `classes.k_max`, `max_len`, `dim` | `text`: class slots per image, tokens per class, feature size |
| `classes.inputs` | `text`: the engine's extra inputs `features` fp16 `[B,k_max,max_len,dim]` and `mask` bool `[B,k_max,max_len]` (a slot with an all-false mask is unused and scores 0) |
| `classes.text_encoder` | `text`: `engine` (relative to the folder), `tokenizer` (a Hugging Face tokenizer: repo id or local folder; padded and truncated to `max_len`), `inputs.ids`/`inputs.mask` int64 `[B,max_len]`, `outputs.features` fp16 `[B,max_len,dim]` / `outputs.mask` bool `[B,max_len]` |
| `postprocess` | `host`: the raw output needs a host post-process and no DeepStream pipeline runs it (`classes.mode` `none`) |
| `source` | how the engine was made; informational |

Here: set-classes engines are `baked` (N = classes x 200, 36 x 36 masks), open-text is `text` (`vision_decoder.engine` + `text_encoder.engine`, N = k_max x 200), prompt-free is `none` + `postprocess: host` (N = 3 x points, masks at imgsz / 14 x 4).

## How it works

**set-classes.** The text embeddings of the classes are ONNX constants, so the engine takes only an image and runs in `nvinfer` like any detector. Cameras with different classes share one engine baked with the union of all of them (`spec_cache.py`); the pipeline keeps each camera's own classes. Because `nvinfer`'s `config-file-path` can be swapped while running, a prompt change moves the pipeline onto another engine without a restart.

```
export.py configs/set_classes.txt   (once per class set)
  -> weight/sam3_{imgsz}_set-classes_{classes}/sam3.engine

ds9_set_classes.py
  N x nvurisrcbin -> nvstreammux -> nvinfer (interval) -> nvtracker
    -> PerCameraFilter (each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**open-text.** The prompt is a runtime input: a text-encoder engine (run from Python when a prompt changes) and a vision-decoder engine (run by `nvinfer`). The plugin injects the text features as non-image input layers; every frame is scored against the union of all cameras' classes and each camera keeps its own. A prompt change rewrites the features and reloads `nvinfer`'s context; no engine is ever rebuilt.

```
export.py configs/open_text.txt   (once)
  -> text_encoder.engine      input_ids + attention_mask -> text_features + text_mask
  -> vision_decoder.engine    pixel_values + text_features + text_mask -> detections + masks

ds9_open_text.py
  sam3open_text.py encodes the classes, writes them to /dev/shm
  N x nvurisrcbin -> nvstreammux -> nvinfer (text features injected by nvdsparsebbox_sam3.cpp) -> nvtracker
    -> PromptLabeler (keeps and labels each camera's own classes) -> tiler -> nvdsosd -> nvv4l2h264enc -> mp4
```

**prompt-free.** One point prompt per grid cell (`grid_stride` in the config, 225 points at imgsz 420) goes through the SAM3 tracker's mask decoder; its 3 masks per point (part, object, whole) come back at 120x120 with a box and a predicted IoU. Nothing says which masks are objects and which are background, so post-process on the host (`test/infer_prompt_free.py`). On COCO val2017 (200 images) the engine at imgsz 420 has a mask of IoU >= 0.5 for 62% of the ground-truth instances before the post-process and 48-57% after it, at 122 ms per frame; an eager run at imgsz 700 reached 74% (not built as an engine).

**Speed knobs.** SAM3 was trained at 1008 only. The exporter rebuilds the position embeddings for the chosen `imgsz` and puts the decoder back into the trained 72 x 72 geometry (cell grid and box size), so boxes stay centred and the right size. Smaller is much faster (1008 -> 420 is about 2.9x) and loses small objects: 420 and up is recommended, 280 is the minimum. Pruning ViT sub-blocks buys more speed (16 blocks: about 20%), but which blocks can go depends on the classes: a list ranked on person/car/chair cost `person` 0.03 AP@0.5 at 420 and `dog` 0.25. So it is done per config: `python prune.py configs/set_classes.txt --images DIR` ranks the 64 sub-blocks on your images against the unpruned model's own detections (no labels needed), keeps those whose mean score drop stays under `--max-drop` (0.02) with no object lost or invented, writes them into `configs/set_classes_pruned.txt` and builds and times that engine (written, not yet run end to end). The ViT attends in 24 x 24-patch windows, and the stock model pads the grid (imgsz / 14) up to a multiple of 24 (so 700 cost as much as 1008's 72 x 72 grid). With `fix = true` (default) the window is stretched over the grid instead: one window for imgsz 336-658, 2 x 2 for 672-994, 3 x 3 of 24 at 1008, the padded 24-window below 336. 700: 204 -> 150 ms at the same accuracy; 420: 90 -> 67 ms (batch 4: 328 -> 215 ms), also at the same accuracy. `--set fix=false` exports stock SAM3 (no box patches either) for comparison.

Measurements, dead ends and the reasons behind these choices: [research/NOTES.md](research/NOTES.md).

## Layout

```
SAM3-Edge/
├── export.py        # SAM3 -> ONNX -> TensorRT from an export config
├── config.py        # reads the export configs, names the engine folder
├── fix.py           # the four imgsz != 1008 fixes (decoder box patches, ViT window, RoPE), switched by fix = true/false
├── configs/         # export configs: set_classes.txt, open_text.txt, prompt_free.txt
├── prune.py         # find the ViT sub-blocks a config can do without, write <config>_pruned.txt, build it
├── deepstream/      # pipelines, configs, the nvinfer plugin source, GUIDE.md, trt11/ (DeepStream 9.2 for TensorRT 11 + Python 3.14)
├── tools/           # compare.py (engines on COCO val2017: AP, per-object diff, paired bootstrap), vis.py (diff panels), bench.py (TensorRT timing), manifest.py (manifest.json for an existing engine)
├── test/            # golden check of an engine, prompt-free inference and COCO recall, fake RTSP cameras
├── research/        # NOTES.md (what was tried and measured, and why) and the experiments behind it: box_fix/, window/, prune/
└── weight/, output/ # engines and videos (not in git)
```

## Updates

**2026-12**
- Dual-licensed Apache-2.0 OR MIT.
- Export settings live in `configs/<mode>.txt` (`export.py <config> [--set key=value]`) instead of command-line flags; the pipelines read the engine's imgsz from them (`[model] export = ...`). `--prune` and its fixed list are gone: `prune.py` finds the sub-blocks to leave out for your classes and images.
- `tools/`: `compare.py` (engines on COCO val2017: AP, per object, paired bootstrap), `vis.py`, `bench.py`. Research notes in `research/NOTES.md`.
- `fix = true` (the default) holds all four imgsz != 1008 fixes: the two decoder box patches, the trained 24 x 24 ViT window stretched to cover the grid instead of padded (windows under 20 patches lose accuracy, so it never goes below 24), and RoPE positions one per patch in all 32 ViT layers. Re-export to get them; 420 `person` on COCO val2017: AP@0.5 0.664 -> 0.665, 90 -> 67 ms per frame (batch 4: 328 -> 215 ms). `fix = false` exports stock SAM3 for comparison.
- Masks: the DeepStream parser resamples each mask over its exact box (it used to cut whole 36 x 36 cells and stretch them, which shrank every mask), and the mask head runs the prompt cross-attention of stock SAM3 that the exporter used to leave out. 420 `person` on COCO val2017: mask IoU 0.545 -> 0.675, boxes unchanged. Rebuild `libnvdsinfer_sam3.so` and re-export to get both. The parser builds with C++17.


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

The code in this repository is dual-licensed under the [Apache License 2.0](LICENSE-APACHE) or the [MIT License](LICENSE-MIT), at your option. The presence-token score gate came from a contribution by IJLee0812. The repository contains no model weights: SAM3 and its checkpoints are Meta's and come under the [SAM License](https://github.com/facebookresearch/sam3/blob/main/LICENSE); DeepStream, TensorRT and CUDA are NVIDIA's and come under their own licenses (`deepstream/trt11/` patches your local copy of the DeepStream sources and redistributes none of them).

This is a personal project, not affiliated with or endorsed by any company.
