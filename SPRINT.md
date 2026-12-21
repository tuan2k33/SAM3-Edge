# SPRINT (2026-12-22)

## Doing
- 2026-12-22: engines at 672 + `interp` in `weight/` (symlink to ext4): `sam3_672_baked_{person,object,car_truck}` (`max_batch` 4), `sam3_672_text`, `sam3_672_baked_external4` (plugin v2, generation tag), `sam3_1344x672_baked_person`, `sam3_952_baked_person`. Baked exports refit a cached shell (`refit.py`, 44-67 s per new class set end to end; floor analysis in NOTES section 7).
- Done 2026-12-22: masks against 1008 (NOTES 3: at 672 as good as 1008), `text` = baked on car and dog (NOTES 4), external vs `text` (NOTES 4), non-square (NOTES 1), export time floor (NOTES 7), 960/p20 = 672/p14 (NOTES 1). Nothing running.

## Next
- Contract: `input.width`/`height` and `classes.external.generation` were added as optional fields without bumping `ovd/1`; bump or keep (user).
- Later: `pad72` on TensorRT (only if small objects at low imgsz matter).
- SA-Co/Gold: the 6 MetaCLIP subsets (images from Roboflow, needs a `ROBOFLOW_API_KEY` in secrets); prompt-free and masks on the same set. Runner: `research/saco/run_trt.py`.

## Stuck
- `external:K:dynamic` does not build on TensorRT 11.5.
