# SPRINT (2026-12-23)

## Goal
Done (2026-12-23, the user's call): no open goal.

## Done when
Met. Set a new Goal before starting anything under Next.

## Doing
Nothing in progress. State of the engines:
- Engines at 672 + `interp` in `weight/` (symlink to ext4): `sam3_672_baked_{person,object,car_truck,dog}` (`max_batch` 4), `sam3_672_text4` (K plugin slots, `ovd/2`), the shared `sam3_text_encoder/`, `sam3_952_baked_person`, `sam3_1008_baked_person`. Baked exports refit a cached shell (`refit.py`, 44-67 s per new class set end to end; floor analysis in NOTES section 7).
- `text` is the plugin-slot engine; the three-engine split is gone (NOTES section 4). Checked: `tools/check_text.py` on `sam3_672_text2` with the shared encoder against `sam3_672_baked_car_truck` (IoU 0.994, score delta max 0.005, tag ok), and deepstream-ovd `run_text.py`.
- 2026-12-22: DETR frame in `fix.py`; the two decoder box patches and the non-square input are gone, 1008 is the cap. `sam3_672_baked_person` ran in deepstream-ovd (2 file sources, boxes and masks fine). Re-exported: `sam3_672_baked_person` and its shell (another one-class 672 set refits it in under a minute). The other engines in `weight/` except 1008 are still the old model: re-export when needed.
- 2026-12-23: `text` engines run only the slots in use (NOTES section 4), checked on 672 K = 4 against the baked engine and in deepstream-ovd (2 file sources, classes 1 -> 2 -> 4 -> 1 live). `sam3_672_text4` is that engine; `text1` and `text2` are deleted, it replaces them.

## Next
- Optional: retrain `prompts/object.pt` on the new decoder (prompt-free AP50 0.608 -> 0.583, accepted by the user for now).
- Optional: SA-Co/Gold: the 6 MetaCLIP subsets (images from Roboflow, needs a `ROBOFLOW_API_KEY` in secrets); prompt-free and masks on the same set. Runner: `research/saco/run.py`.

## Stuck
- Nothing.
