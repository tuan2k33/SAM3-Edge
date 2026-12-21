# SPRINT (2026-12-22)

## Doing
- 2026-12-22: engines at 672 + `interp` in `weight/` (symlink to ext4): `sam3_672_baked_{person,object,car_truck}` (`max_batch` 4), `sam3_672_text`, `sam3_672_baked_external4`. Checked: baked person = text person on COCO (AP50 0.833), `check_split` ok; deepstream-ovd `run_text` (with a prompt-free camera) and `run_external` run. Open: `run_baked` hung twice with the old `max_batch` 16 engines (one source delivered no frames); rerun `run_baked` once with the batch-4 engines to confirm the VRAM cause.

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
- SA-Co/Gold: SA-1B subset done (NOTES section 2; annotations and SA-1B images in `test/data/saco_gold`, terms accepted by the user on Hugging Face). Next:
  1. Faster runner before more runs: images resized once per size and cached as uint8 on ext4 (`~/.dev/cache/saco`), loaded by a `DataLoader` with workers, ViT and head as TensorRT `text` engines (ViT batched over images, head over phrases), eager only to spot-check a few images.
  2. The 6 MetaCLIP subsets: images from Roboflow (needs a `ROBOFLOW_API_KEY` in secrets).
  3. Prompt-free and masks on the same set.
