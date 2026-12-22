# SPRINT (2026-12-22)

## Doing
- Engines at 672 + `interp` in `weight/` (symlink to ext4): `sam3_672_baked_{person,object,car_truck,dog}` (`max_batch` 4), `sam3_672_text{1,2,4}` (K plugin slots, `ovd/2`), the shared `sam3_text_encoder/`, `sam3_1344x672_baked_person`, `sam3_952_baked_person`, `sam3_1008_baked_person`. Baked exports refit a cached shell (`refit.py`, 44-67 s per new class set end to end; floor analysis in NOTES section 7).
- `text` is the plugin-slot engine; the three-engine split is gone (NOTES section 4). Checked: `tools/check_text.py` on `sam3_672_text2` with the shared encoder against `sam3_672_baked_car_truck` (IoU 0.994, score delta max 0.005, tag ok), and deepstream-ovd `run_text.py`.

## Next
- Contract: `input.width`/`height` were added to `ovd/1` as optional fields without a bump; bump or keep (user).
- Later: `pad72` on TensorRT (only if small objects at low imgsz matter).
- SA-Co/Gold: the 6 MetaCLIP subsets (images from Roboflow, needs a `ROBOFLOW_API_KEY` in secrets); prompt-free and masks on the same set. Runner: `research/saco/run.py`.

## Stuck
- Running only the k slots in use (data-dependent rows) does not build on TensorRT 11.5.
