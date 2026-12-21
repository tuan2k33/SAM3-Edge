# SPRINT (2026-12-21)

## Doing
- Re-measure the imgsz != 1008 fixes against the stock 1008 model's output (rule in CLAUDE.md) and put the numbers in place of the COCO-label ones. Box fix: residual study running (`research/box_fix/residual*.py`, logs in `output/box_residual/`), NOTES section 5. Next: section 7 "The three fixes at 420, one by one" (8 combinations), then AP at 336 / 672 / 1008 to settle the default imgsz.

## Decisions
- Open: default imgsz is 672 for now (was 420); confirm or change after the re-check against 1008. Existing engines are 420 (`weight/sam3_420_*`).
- Open: un-park prompt-free as a learned-prompt `baked` engine (fits `ovd/1` as is)? If yes, where the `.pt` lives (now only `output/prompt_free_learned/all_t8.pt`).

## Next
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd): `run_baked.py` fps with masks vs `output-instance-mask=0`.
- Later: masks against the 1008 mask (NOTES section 9); 960/p20 vs 672/p14 box tightness; non-square inputs (`W x H`) for camera aspect ratios (1:1 / 2:1 / 4:1 grids, squash vs pad).
- Idea: stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark); its images need Meta/Roboflow terms the user has to accept.
