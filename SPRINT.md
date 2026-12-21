# SPRINT (2026-12-21)

## Doing
- Re-measure the imgsz != 1008 fixes against the stock 1008 model's output (rule in CLAUDE.md) and put the numbers in place of the COCO-label ones. Box fix: residual study running (`research/box_fix/residual*.py`, logs in `output/box_residual/`), NOTES section 5. Next: section 7 "The three fixes at 420, one by one" (8 combinations), then AP at 336 / 672 / 1008 to settle the default imgsz.

## Decisions
- Open: default imgsz is 672 for now (was 420); confirm or change after the re-check against 1008. Existing engines are 420 (`weight/sam3_420_*`).
- Open: un-park prompt-free as a learned-prompt `baked` engine (fits `ovd/1` as is)? If yes, where the `.pt` lives (now only `output/prompt_free_learned/all_t8.pt`).

## Next
- After the section 7 re-measure: survey RoPE use in the ViT (16 heads x 64 dims, 16 frequencies per axis, theta 10000): per layer and head, Q/K energy per frequency band, attention weight against distance, and the effect of the position step (1/3, 1, 1/4, off) per layer against the 1008 output; at 1008 and 672. Explains why `GLOBAL_ROPE = "one"` barely matters and whether another step is worth trying (as an improvement, judged on held-out GT, not as a fix).
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd): `run_baked.py` fps with masks vs `output-instance-mask=0`.
- Later: masks against the 1008 mask (NOTES section 9); 960/p20 vs 672/p14 box tightness; non-square inputs (`W x H`) for camera aspect ratios (1:1 / 2:1 / 4:1 grids, squash vs pad).
- Idea: stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark); its images need Meta/Roboflow terms the user has to accept.
