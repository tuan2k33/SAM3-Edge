# SPRINT (2026-12-21)

## Doing
- Nothing running. Code is ahead of the engines: `fix.py` now gives the global ViT layers `interp` and the default imgsz is 672, but every engine in `weight/` is an older 420 build (global RoPE `one`). Re-export what is used: `python3 export.py configs/baked.txt` (empty `classes` = prompt-free), `configs/text.txt`.

## Next
- **Non-square inputs** (priority): `W x H` for camera aspect ratios; grids that are whole 24-windows (1:1, 2:1, 4:1), squash vs pad, judged against the 1008 output of the same frames.
- External text (`plugin/`, NOTES section 11): a generation tag so in-flight frames keep their labels, a stream-only sync in `run_external.py` (deepstream-ovd), ship the plugin `.so` with the engine folder.
- Measure the head batch vs loop: `head.engine` 1 row x 5 calls vs 5 rows x 1 call (`tools/bench_head.py`).
- Compound prompts: `person` vs `person using phone`, `person walking a dog`, `person riding a bicycle` on a street video: does the score select the right people or every person?
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd): `run_baked.py` fps with masks vs `output-instance-mask=0`.
- Later: masks against the 1008 mask (NOTES section 8); 960/p20 vs 672/p14 box tightness; `pad72` on TensorRT.
- Idea: stock vs `fix = true` on SA-Co/Gold (SAM3's own benchmark); its images need Meta/Roboflow terms the user has to accept.
