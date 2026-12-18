# SPRINT (2026-12-18)

## Doing
- Nothing open since 2026-11-13 (pruning made opt-in again).

## Next
- Real cameras through the DeepStream pipelines (only file sources and fake RTSP so far).
- Prompt-free 700 engine if the GPU memory allows (625 points ran out of 4 GB).

## Stuck
- `~/.dev/data` was wiped on 2026-11-28. COCO val2017 is back (`coco/val2017.zip`, `coco/instances_val2017.json`), so the AP and recall scripts can run again. Still missing: `test/data/coco128` and `pedestrians.mp4`, `pedestrians_2min.mp4` (test/rtsp_serve.py, NOTES).
- `golden.py check` cannot pass until `coco128` is restored (it asserts every golden image is present); set `VAL2017_ZIP=test/data/coco/val2017.zip`, the default path points to the deleted `projects/ModelEdge`. Golden files in `test/golden/` are in the repo.
