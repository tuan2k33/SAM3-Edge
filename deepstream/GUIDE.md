# Running the DeepStream pipelines

Two pipelines, one per prompt mode. Both read RTSP (or `file://`) sources, run one shared `nvinfer` + NvSORT tracker, and write an annotated H264 mp4 to `output/`. Both reload prompts while running when you edit their config file.

| | `ds9_set_classes.py` | `ds9_open_text.py` |
|---|---|---|
| Engine | `export.py configs/set_classes.txt`: classes baked in, one engine per class set | `export.py configs/open_text.txt`: built once, prompts are runtime inputs |
| Config | `config_set_classes.txt` | `config_open_text.txt` |
| Changing a prompt | another engine (built on demand, minutes) or, if the union of classes is unchanged, only the per-camera filter | text features re-encoded and reloaded (well under a second) |
| Limits | cost grows with the number of classes in the union | up to `k_max` (5) different classes over all cameras, up to `max_batch` (4) cameras |

## 1. Environment

**This repo's setup: DeepStream 9.2 with TensorRT 11.4 and Python 3.14, no sudo.** DeepStream 9.2 is released for TensorRT 10.16 and Python 3.12; `trt11/setup.sh` unpacks it into `~/.dev/deepstream`, rebuilds the two libraries and the Python binding that depend on those versions, and builds the SAM3 plugin. Why each step is needed: [research/NOTES.md](../research/NOTES.md), section 3.

```bash
bash deepstream/trt11/setup.sh        # once, from the repo root; about a minute after the 1.4 GB download
source deepstream/env_local.sh        # in every shell that runs a pipeline
```

**A stock DeepStream install** (`/opt/nvidia/deepstream/deepstream`, its own TensorRT 10 and Python 3.12) also works: build the engines on that machine (an engine only loads in the TensorRT major version that built it) and build the plugin yourself:

```bash
cd deepstream && g++ -shared -fPIC -O2 -std=c++17 -o libnvdsinfer_sam3.so nvdsparsebbox_sam3.cpp \
    -I/opt/nvidia/deepstream/deepstream/includes -I/usr/local/cuda/include
```

All `gpu-id` properties must stay `0`; pick the GPU with `CUDA_VISIBLE_DEVICES=N`. On WSL2 set `DS_NVBUF_MEMTYPE=1` (`env_local.sh` does). `DS_ROOT` overrides the DeepStream path, `DS_CONFIG` the config file.

## 2. set-classes

```bash
python3 export.py configs/set_classes.txt --set classes=adult,child,phone      # from the repo root
# -> weight/sam3_420_set-classes_adult_child_phone/ : sam3.onnx, sam3.engine, config_infer.txt, labels.txt
```

`config_set_classes.txt`:

```ini
[sources]
urls =
    rtsp://user:pass@192.168.1.10:554
    rtsp://user:pass@192.168.1.11:554

[model]
# imgsz, fix, prune... of the engine: its export config, relative to this file
export = ../configs/set_classes.txt
classes = adult, child, phone   # for cameras with no [camN] section
conf = 0.4

[cam0]
classes = adult, phone

[cam1]
classes = child

[pipeline]
width = 1920
height = 1080
infer_interval = 4
run_seconds = 60
```

```bash
cd deepstream && ../.venv/bin/python ds9_set_classes.py
```

All cameras share one engine baked with the union of their classes (sorted, so the same set always maps to the same `weight/` folder); the pipeline then keeps each camera's own classes. If the engine for a union does not exist it is built by calling `export.py` with the export config and `classes` set to the union (minutes, on the device of the config: `cpu` by default; export it beforehand to start at once).

## 3. open-text

```bash
python3 export.py configs/open_text.txt        # once; -> weight/sam3_420_open-text/{text_encoder,vision_decoder}.{onnx,engine}
```

`config_open_text.txt`:

```ini
[sources]
urls =
    rtsp://user:pass@192.168.1.10:554
    rtsp://user:pass@192.168.1.11:554

[cam0]
prompt = forklift, person

[cam1]
prompt = spilled liquid on the floor

[model]
conf = 0.3
# imgsz, k_max, max_batch of the engine: its export config
export = ../configs/open_text.txt

[pipeline]
width = 1280
height = 720
infer_interval = 5
run_seconds = 60
```

```bash
cd deepstream && ../.venv/bin/python ds9_open_text.py
```

Each camera gets a comma-separated class list. Every frame is scored against the union of all cameras' classes (at most `k_max` different classes, read from the export config) and each camera keeps its own. Unused class slots still cost decoder time. More cameras than `max_batch` needs an engine exported with a bigger `max_batch`. Editing the config while running re-encodes the new prompts and reloads `nvinfer`'s context; the engine never changes.

## 4. Config fields

| Field | Meaning |
|---|---|
| `urls` | one source per line: `rtsp://`, `rtspt://` (RTSP over TCP, use it if the picture breaks up) or `file:///abs/path.mp4` |
| `export` | the export config of the engine (`../configs/set_classes.txt` or `../configs/open_text.txt`, relative to the pipeline config). At start the pipeline checks that the engine's input size is the config's `imgsz` |
| `conf` | score threshold |
| `classes` / `prompt` | comma-separated class names; under `[model]` the fallback (set-classes), under `[camN]` that camera's |
| `width` / `height` | pipeline resolution, every source is scaled to it |
| `infer_interval` | infer every N+1 frames, the tracker fills the rest |
| `run_seconds` | stop after N seconds; 0 = until Ctrl+C |
| `output_file` | default: a timestamped file in `output/` |

Do not commit a config that holds camera credentials.

Export configs (`configs/*.txt`, section `[export]`, read by `config.py`; `export.py <config> --set key=value` overrides a key for one run):

| Field | Meaning |
|---|---|
| `mode` | `set-classes`, `open-text` or `prompt-free` |
| `imgsz` | SAM3 input size of the engine: square, trimmed down to a multiple of 14 (420 and up recommended, 280 the minimum, 1008 the trained size) |
| `fix` | `true` (default): the imgsz != 1008 fixes (`fix.py`); `false`: stock SAM3, `_stock` engine folder |
| `classes` | set-classes: the classes of a manual export (the pipeline replaces them by the union of its cameras') |
| `k_max` | open-text: class slots baked into the engine |
| `min_batch`, `opt_batch`, `max_batch` | TensorRT batch profile (`max_batch` = most cameras; open-text uses only `max_batch`) |
| `grid_stride`, `min_area`, `max_area` | prompt-free: one point every N patches; the host post-process thresholds of `test/infer_prompt_free.py` |
| `checkpoint`, `opset`, `device` | `facebook/sam3`, 17, `cpu` (the FP32 model does not fit a 4 GB GPU) |
| `trt_args` | extra `trtexec` flags, e.g. `--memPoolSize=workspace:1536 --builderOptimizationLevel=1` on low-RAM machines |
| `prune` | ViT sub-blocks to leave out (`attention:24, mlp:27, ...`), written by `prune.py`; empty = none; `_pruned` engine folder |

## 5. Good to know

- **The resolution is fixed at export.** Only the batch is dynamic: the exporter rebuilds the ViT's rotary embeddings and re-tiles the position embedding for one grid size at trace time, so another `imgsz` means another export, not another TensorRT profile.
- **After a prompt change**, tracks from before it keep their old class number for a few seconds, so labels can be wrong during the transition.
- **Testing without cameras:** `python3 test/rtsp_serve.py test/data/video.mp4 2` serves `rtspt://127.0.0.1:8554/cam0` and `cam1` from an H264 mp4 (system Python, it uses `libgstrtspserver`).
- **Parser unit test** (no DeepStream needed): `g++ -std=c++17 -I deepstream/test deepstream/test/test_parser.cpp -o deepstream/test/test_parser && deepstream/test/test_parser`.
- Encoder, tracker and other pipeline pitfalls that cost time once: [research/NOTES.md](../research/NOTES.md), section 9.
