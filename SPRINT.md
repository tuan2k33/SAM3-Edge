# SPRINT (2026-12-19)

## Doing
- ViT window / RoPE study finished and shipped as `fix = true` (`research/NOTES.md` sections 7 and 10, conclusion at the end of 10); 420 engines re-exported. Repo cleaned up: `research/NOTES.md` is the one research record, reusable scripts in `tools/`.
- Export settings moved to `configs/<mode>.txt` (`export.py <config> [--set key=value]`); pipelines read imgsz/k_max/max_batch from them. `--prune` replaced by `prune.py` (per config, ranked on the user's images).
- `export.py` only exports: the four imgsz fixes moved to `fix.py` (`set_fix`, `apply_vit`), `export_config.py` renamed `config.py`; eager outputs checked bit-identical to the old code.

## Decisions for the user
- Open: whether the DeepStream configs / README examples should move from 420 to a larger size now that 700 no longer pays for padding (700 `auto`: 150 ms, AP@0.5 0.85 vs 0.66 at 420).
- Decided 2026-12-19: `fix = true` (default) = box patches + stretched 24-window (m = 24) + raw RoPE in all 32 ViT layers, `fix = false` = stock; default imgsz 420, recommended 420+, minimum 280. Raw RoPE in the 4 global layers costs about 0.006-0.008 AP@0.5 on TensorRT at 420/588: accepted.

## Next
- `prune.py`: written, not verified end to end (the 50-image test was stopped during the ranking, ~1 min per sub-block). Run it on a small set (e.g. `--n 20`), check the list with `tools/compare.py engines`, and consider ranking on fewer images to speed it up.
- Run the DeepStream pipelines once with the export configs (`[model] export`, engine size check, K_MAX from the config): only the config reading and the engine check were run, not a pipeline.
- `test/golden/person_420.npz` still holds the pre-2026-12-19 engine (24 + interp): regenerate it with `golden.py save` once `test/data/coco128` is back (the check asserts those 8 images too).
- Run the DeepStream pipelines on TensorRT 11.5 with the re-exported 420 engines (only Python/trtexec were run on 11.5 so far); `deepstream/trt11/setup.sh` was built against 11.4.
- open-text and prompt-free accuracy with the new defaults: rebuilt, not measured.
- Real cameras through the DeepStream pipelines (only file sources and fake RTSP so far).
- Prompt-free at a larger imgsz if the GPU memory allows (625 points at 700 ran out of 4 GB).
- Idea, not started: evaluate stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark, more complete labels than COCO); read its license and access terms first.

## Stuck
- `~/.dev/data` was wiped on 2026-11-28. COCO val2017 is back (`coco/val2017.zip`, `coco/instances_val2017.json`), so the AP and recall scripts can run again. Still missing: `test/data/coco128` and `pedestrians.mp4`, `pedestrians_2min.mp4` (test/rtsp_serve.py, NOTES).
- `golden.py check` cannot pass until `coco128` is restored (it asserts every golden image is present); set `VAL2017_ZIP=test/data/coco/val2017.zip`, the default path points to the deleted `projects/ModelEdge`. Golden files in `test/golden/` are in the repo.
