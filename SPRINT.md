# SPRINT (2026-12-21)

## Doing
- Nothing running. Code is ahead of the engines: `fix.py` now gives the global ViT layers `interp` and the default imgsz is 672, but every engine in `weight/` is an older 420 build (global RoPE `one`). Re-export what is used: `python3 export.py configs/baked.txt` (empty `classes` = prompt-free), `configs/text.txt`.

## Next
- **Non-square inputs** (priority): `W x H` for camera aspect ratios; grids that are whole 24-windows (1:1, 2:1, 4:1), squash vs pad, judged against the 1008 output of the same frames.
- External text to production (`plugin/`, NOTES section 4), in order:
  1. Generation tag: the plugin writes a generation number next to the detections (or into the class column, as `run_text.py` does), so 1-2 in-flight frames keep the labels of the features they were computed with; a contract change, README of deepstream-ovd first.
  2. `run_external.py` (deepstream-ovd): sync only the encoder stream before `ovd_set_text`, not the whole device.
  3. Buffer race: `ovd_set_text` must never write the buffer an enqueued inference is reading (double buffer, swap on the next enqueue); check with a class change every frame on 2 cameras (no torn rows, labels match `tools/check_external.py`).
  4. Ship `libovd_text.so` in the engine folder, named in `manifest.json` (`classes.external.plugin`), so the app loads it without a path in its config.
  5. Then decide whether external replaces `text` (`ovd/2`) for few cameras: fps, switch time and memory side by side.
- Measure the head batch vs loop: `head.engine` 1 row x 5 calls vs 5 rows x 1 call (`tools/bench_head.py`).
- Compound prompts: `person` vs `person using phone`, `person walking a dog`, `person riding a bicycle` on a street video: does the score select the right people or every person?
- Measure the CPU side of masks in deepstream-ovd (copy to host, parser resample, nvdsosd): `run_baked.py` fps with masks vs `output-instance-mask=0`.
- Later: masks against the 1008 mask (NOTES section 3); 960/p20 vs 672/p14 box tightness; `pad72` on TensorRT.
- SA-Co/Gold (SAM3's own benchmark: concept prompts, many per image):
  1. Fetch the dataset pages (Hugging Face / Roboflow / Meta) and list for the user the terms of the images and annotations (licence, commercial use, redistribution); the user accepts them, never the agent.
  2. Download into `test/data/saco_gold` (only new files), a loader next to `tools/compare.py`.
  3. Stock 1008 vs `fix = true` at 336 / 672 against the 1008 output (the usual bias / scatter / lost / invented table), plus one row of stock 1008 vs the GT for reference.
  4. Prompt-free and compound prompts on the same set.
