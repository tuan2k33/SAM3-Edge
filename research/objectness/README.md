# Class-agnostic objectness (boxes only, no class) for the edge

Study of 2026-12-21: from one frame, which regions are objects and which are background, boxes only, no label. Target: a `baked` engine with one class `object` under the engine contract `ovd/1` (deepstream-ovd).

## Verdict

- **Best usable today: OWLv2 B/16 (ensemble checkpoint), image-only path (ViT + box head + objectness head, no text), at its native 960.** Apache-2.0 code and weights. On the 60 non-VOC COCO classes it finds 87% of objects at IoU 0.5 within 100 boxes (AR@100 0.627), as well as a COCO-supervised D-FINE-S finds them (0.625), and better than Grounding DINO tiny with the prompt `object.` (0.619) at a third of its eager cost. It exports as one plain ViT graph (built here: `export_owlv2.py`, `ovd/1` manifest, `baked` `["object"]`): the FP16 engine matches eager PyTorch (AR@100 0.593 vs 0.592 on the same stretched input) and runs in **47 ms at batch 1 on the RTX 3050 Ti** (trtexec GPU compute median 47.4 ms; eager 82 ms), 184 MB, peak eager memory 640 MiB.
- **Its weak points:** (1) it only works at 960: at 768/640/480 the boxes fall apart (AR@100 0.60 -> 0.22 at 640), so the ViT sees 3600 tokens and costs 82 ms eager; (2) the objectness score ranks poorly against what COCO labels (class-less AP@0.5 0.40 vs 0.74 for D-FINE): it fires on everything object-like, COCO class or not, so a threshold has to be set per scene; (3) one box per 16 px patch, so a host NMS is required (the `ovd/1` parser does it).
- **Everything else measured is worse or slower:** Grounding DINO tiny `object.` 0.584 AR@100 (all) at 261 ms eager; MM-Grounding-DINO tiny (V3Det) 0.522; OWLv2 text query "a photo of an object" 0.494; the self-trained-only OWLv2 checkpoint 0.513.
- **Versus SAM3 with a learned prompt** (the other agent's runs, `output/prompt_free_learned/dets_*_420_n500.json`, same 500 images, scored with `score.py`): the prompt trained on all 80 classes (`all_t8`, its TRT `baked` engine scores the same) reaches all R@.5 0.748, AR@100 0.456, AP50 0.474; the prompt trained on VOC classes only (`voc_t8`, the honest open-world test) gets **unseen AR@100 0.426, R@.5 0.666**, against OWLv2's 0.627 / 0.872. So OWLv2 objectness finds more objects and places the boxes better (AR@100 is IoU-averaged; SAM3 runs at 420 here, OWLv2 at 960), while the SAM3 prompt ranks better (AP50 0.47 vs 0.40; its top-3 boxes 0.67 on labelled objects vs 0.57) and also gives masks. The words `object` / `thing` alone give SAM3 AR@100 0.27 / 0.32. The project README's "box AR@100 0.75" for the learned prompt matches what `score.py` calls R@.5 (0.748), not the IoU-averaged AR@100.
- **Licence filter:** CutLER/VideoCutLER (CC BY-NC-SA), GGN (CC BY-NC), FreeSOLO (NVIDIA non-commercial) are out; YOLO-World (GPL-3.0), YOLOE / Ultralytics / FastSAM (AGPL-3.0) are out. Usable: OWLv2, Grounding DINO, OmDet-Turbo, SAM/SAM 2, OLN, LDET, UDOS, GOOD (Apache-2.0 / MIT).
- **Next step:** (1) Run the built folder `output/objectness/owlv2_960_baked_object/` (`owlv2.engine` + `manifest.json`, `baked` `["object"]`, no masks) in deepstream-ovd `run_baked.py` with classes `object`, after making its nvinfer config use a bilinear `scaling-filter` (see below; deepstream-ovd's change, not done here), and set the score threshold on real camera frames (objectness has no calibrated cut-off). (2) To get under ~10 ms: distil it into a one-class D-FINE-S/M (Apache-2.0, already ovd/1-shaped): pseudo-boxes from the 960 engine (with part suppression) on unlabelled frames, plus Objects365 / V3Det boxes collapsed to one class, train at 640. The COCO-supervised D-FINE-S already reaches 0.625 unseen AR@100 here at 640, so the architecture is not the limit; generalisation beyond COCO classes is the open question and needs a non-COCO test set (LVIS rare classes or the user's own footage). Fine-tuning OWLv2 at 640 (position embeddings + heads, distilled from its own 960 output) is the cheaper alternative but stays a ViT (34 ms eager at 640).

**Edge speed.** Measured: 47 ms TRT FP16 batch 1 at 960 on the RTX 3050 Ti laptop GPU (~21 fps for one camera). Jetson, not measured: AGX Orin is in the same FP16 class as this GPU (expect ~40-60 ms), Orin NX roughly 2x slower, Orin Nano roughly 4x (~200 ms, not real-time). The 640 ONNX exported fine but its trtexec build failed (log not kept; not pursued because 640 is not usable, see below).

## Protocol

- First 500 COCO val2017 images by id (3504 non-crowd instances: 2047 of the 20 PASCAL VOC classes = "seen", 1457 of the other 60 = "unseen"). Images read from `test/data/coco/val2017.zip`.
- Every box is class `object`. Per image: class-agnostic NMS at IoU 0.5 (one exception marked), the best 100 boxes by score.
- `score.py` (pycocotools): **R@.5** = recall at IoU 0.5 with 100 boxes; **AR@10 / AR@100** = recall averaged over IoU 0.5:0.95 with 10 / 100 boxes; **AP50** = class-less AP at IoU 0.5. For "seen" and "unseen" the ground truth of the other subset is turned into crowd regions (ignored), so a box on a seen object is neither a hit nor a false positive for the unseen numbers. Unlike the open-world papers, boxes on the other subset still use up the budget of 100.
- "Unseen" is only a true held-out set for detectors trained on VOC classes. Every model here saw COCO-like data (OWLv2: WebLI pseudo-labels, then human-labelled detection data; Grounding DINO: O365, GoldG, ...; D-FINE: COCO itself), so read unseen as "the 60 classes other than the VOC 20", a mix of common and rarer objects. D-FINE-S trained on all 80 COCO classes is a closed-set reference, not an open-world candidate.
- Eager PyTorch FP16 (`model.half()`), batch 1, RTX 3050 Ti 4 GB laptop, WSL2; time = model forward only (GPU synchronised, after 5 warm-up runs, median over 500 images), no pre-processing, no NMS. The GPU was shared with other jobs under `~/.dev/gpu.lock` (exclusive while timing).
- OWLv2 input: pad bottom/right to a square with grey (its own processor) or `stretch` (what `ovd/1` feeds); Grounding DINO: shortest side = imgsz (max 1333), aspect kept; D-FINE: stretch to 640.

## Results (500 COCO val2017 images)

| Model, input | ms eager | box/img | all R@.5 | all AR@100 | all AP50 | seen R@.5 | seen AR@100 | unseen R@.5 | unseen AR@10 | unseen AR@100 | unseen AP50 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **OWLv2 B/16 ens. objectness, 960 pad** | 82 | 100 | 0.861 | **0.603** | 0.401 | 0.858 | 0.589 | **0.872** | 0.456 | **0.627** | 0.483 |
| OWLv2 B/16 ens. objectness, 960 stretch | 82 | 100 | 0.850 | 0.592 | 0.394 | 0.842 | 0.578 | 0.867 | 0.448 | 0.616 | 0.486 |
| OWLv2 B/16 ens. objectness, 768 pad | 49 | 100 | 0.795 | 0.385 | 0.347 | 0.790 | 0.375 | 0.808 | 0.290 | 0.401 | 0.413 |
| OWLv2 B/16 ens. objectness, 640 pad | 34 | 100 | 0.670 | 0.219 | 0.236 | 0.663 | 0.211 | 0.683 | 0.151 | 0.231 | 0.295 |
| OWLv2 B/16 ens. objectness, 640 stretch | 34 | 100 | 0.672 | 0.219 | 0.235 | 0.662 | 0.210 | 0.689 | 0.154 | 0.232 | 0.300 |
| OWLv2 B/16 ens. objectness, 640, NMS 0.7 | 34 | 100 | 0.697 | 0.244 | 0.238 | 0.687 | 0.236 | 0.712 | 0.154 | 0.257 | 0.297 |
| OWLv2 B/16 ens. objectness, 480 pad | 18 | 100 | 0.427 | 0.102 | 0.074 | 0.434 | 0.105 | 0.418 | 0.052 | 0.098 | 0.087 |
| OWLv2 B/16 self-trained only (`owlv2-base-patch16`), 960 | 82 | 100 | 0.791 | 0.513 | 0.372 | 0.809 | 0.517 | 0.771 | 0.311 | 0.509 | 0.337 |
| OWLv2 B/16 ens., text "a photo of an object", 960 | 98 | 100 | 0.719 | 0.494 | 0.099 | 0.676 | 0.457 | 0.785 | 0.262 | 0.551 | 0.109 |
| Grounding DINO tiny, `object.`, 800 | 261 | 100 | 0.811 | 0.584 | 0.335 | 0.795 | 0.561 | 0.838 | 0.423 | 0.619 | 0.384 |
| Grounding DINO tiny, `object.`, 512 | 159 | 100 | 0.787 | 0.558 | 0.334 | 0.763 | 0.534 | 0.823 | 0.418 | 0.596 | 0.382 |
| MM-Grounding-DINO tiny (O365+GoldG+V3Det), `object.`, 800 | 262 | 100 | 0.781 | 0.522 | 0.380 | 0.777 | 0.510 | 0.791 | 0.378 | 0.543 | 0.342 |
| OmDet-Turbo Swin-T, `object`, 640 (its processor) | 54 | 100 | 0.801 | 0.566 | 0.376 | 0.826 | 0.577 | 0.770 | 0.351 | 0.553 | 0.287 |
| SAM3 420 + learned prompt trained on VOC classes (`voc_t8`, other agent) | - | 100 | 0.729 | 0.450 | 0.472 | 0.773 | 0.468 | 0.666 | 0.302 | 0.426 | 0.264 |
| SAM3 420 + learned prompt trained on all 80 classes (`all_t8`, TRT `baked` engine) | - | 100 | 0.748 | 0.456 | 0.474 | 0.777 | 0.463 | 0.708 | 0.345 | 0.447 | 0.383 |
| SAM3 420 + the 80 COCO class names (`coco80`) | - | 100 | 0.740 | 0.461 | 0.581 | 0.752 | 0.467 | 0.727 | 0.364 | 0.455 | 0.522 |
| SAM3 420 + word `object` | - | 100 | 0.480 | 0.272 | 0.046 | 0.374 | 0.190 | 0.631 | 0.279 | 0.389 | 0.061 |
| *D-FINE-S COCO (all 80 classes supervised; max class score), 640* | 49 | 85 | 0.891 | 0.632 | 0.740 | 0.903 | 0.639 | 0.879 | 0.464 | 0.625 | 0.673 |
| **OWLv2 objectness TensorRT FP16 engine (`export_owlv2.py`), 960 stretch, bilinear resize** | **47** (TRT) | 100 | 0.850 | 0.593 | 0.393 | 0.842 | 0.579 | 0.868 | 0.448 | 0.617 | 0.485 |
| same engine, input resized with `cv2.INTER_AREA` (nearest-like when enlarging) | 47 (TRT) | 100 | 0.797 | 0.474 | 0.322 | 0.793 | 0.458 | 0.808 | 0.352 | 0.497 | 0.408 |

All rows: `output/objectness/scores.csv` and `scores_sam3_learned.csv` (not in git); predictions `output/objectness/*.json`.

Reading the table:

- **OWLv2 objectness is the best open-vocabulary objectness here**, and it is the only candidate whose class-free path needs no text at all. On unseen classes its recall equals the COCO-supervised D-FINE-S (AR@100 0.627 vs 0.625, R@.5 0.872 vs 0.879), on seen classes it is behind (0.589 vs 0.639).
- **Its scores are not a COCO detector's scores.** AP50 0.40 against 0.74, AR@10 0.35 against 0.48. `score.py --top 3` breaks the 3 best boxes per image down: OWLv2 0.57 on a labelled object (IoU >= 0.5), 0.21 inside one (a part), 0.05 around several, 0.17 elsewhere (an unlabelled thing or background); Grounding DINO `object.` 0.51 / 0.17 / 0.07 / 0.25; D-FINE 0.79 / 0.09 / 0.02 / 0.10. So objectness ranks parts and unlabelled things as high as whole objects: the score threshold has to be tuned per scene, and part boxes need suppressing (e.g. drop a box mostly inside a higher-scored one) if only whole objects are wanted. Seen AP50 (0.25) is below unseen (0.48) for every objectness model, likely the same cause (people and their parts dominate the seen subset); not broken down further.
- **Resolution: OWLv2 does not transfer below 960.** Interpolated position embeddings at 640 keep some recall at IoU 0.5 (0.67) but the boxes are badly placed (AR@100 0.22); 480 is useless. No cheaper OWLv2 operating point exists without fine-tuning at the lower size.
- **Stretch vs pad** (the `ovd/1` input is a stretch): -0.01 AR@100 at 960, nothing at 640. Fine for the contract.
- **NMS 0.7 instead of 0.5** helps a little (+0.025 AR@100 at 640): denser per-patch boxes keep more neighbours. Not re-measured at 960.
- **The resize filter matters: -0.12 AR@100.** The same engine fed images enlarged with `cv2.INTER_AREA` (which behaves like nearest when enlarging; COCO images are ~640 wide) drops from 0.593 to 0.474; with bilinear it matches eager exactly. In DeepStream, `nvinfer`'s `scaling-filter` defaults to 0 (nearest): set it to bilinear (1) or better for this engine. deepstream-ovd's generated nvinfer config does not set it today, and `ovd/1` has no field for it.
- **OmDet-Turbo `object`** (54 ms eager, the fastest open-vocabulary model here after OWLv2 at 640) is better on seen (0.577) than unseen (0.553): its vocabulary training shows; overall 0.566.
- **Grounding DINO `object.`** is close on unseen recall (0.619) but 3x slower eager, and its engine is a text-conditioned graph (GroundingDINO-Edge builds those). MM-GDINO's bigger vocabulary did not make `object` a better prompt.
- **OWLv2 self-training-only checkpoint** is clearly worse than the ensemble one (a weight-space ensemble of the self-trained and the human-label fine-tuned model, OWLv2 paper): 0.513 vs 0.603.

## Survey: class-agnostic detectors and objectness methods

Licence checked on the repository (`gh api repos/<repo>/license`) and the Hugging Face model card on 2026-12-21. "Out" = not usable in a commercial product (non-commercial or copyleft). Reported open-world numbers are the authors' own on the standard benchmark (train on the 20 VOC classes of COCO train2017, box AR@100 on the 60 non-VOC classes of COCO val2017; those papers do **not** count proposals on seen objects against the budget of 100, so they read higher than our protocol, which does). Speeds are the papers' or our estimates, flagged.

| Method | Idea | Licence (code / weights) | Weights | ONNX / TensorRT | Speed | Reported open-world numbers |
|---|---|---|---|---|---|---|
| **OLN** (Kim et al., RA-L 2022) | Faster R-CNN whose RPN and head score localisation quality (centerness, IoU) instead of foreground vs background | **Apache-2.0** (mcahny/object_localization_network, mmdet 2.x) | VOC-trained R50 checkpoint in the repo | Two-stage mmdet: via mmdeploy, RoIAlign + NMS plugins; doable, not trivial | 120 ms/img (UDOS paper, R50-FPN) | VOC->non-VOC box AR@100 32.5-33.4; COCO->LVIS non-COCO 27.4 |
| **LDET** (Saito et al., ECCV 2022) | Copy-paste training objects on synthetic background so unlabeled objects are not learned as background | **MIT** (ksaito-ut/openworld_ldet, detectron2) | yes | detectron2 Mask R-CNN: export via detectron2 tracing; doable | ~Mask R-CNN | box AR@100 30.9 |
| **GGN** (Wang et al., CVPR 2022) | Pairwise-affinity grouping makes pseudo masks for unlabeled objects | **Out**: CC BY-NC 4.0 | yes | - | 90 ms | box AR@100 31.5-31.6 |
| **UDOS** (Kalluri et al., 2023) | Bottom-up part proposals grouped and refined top-down | **MIT** (tarun005/UDOS) | yes | Mask R-CNN + grouping step on host | 130 ms | box AR@100 33.5 (AR@300 41.6) |
| **GOOD** (Huang et al., ICLR 2023) | OLN trained with pseudo boxes mined from depth / normal maps (Omnidata, training time only) | **MIT** (autonomousvision/good) | yes | Same as OLN (RGB-only at inference) | as OLN | box AR@100 **39.3** (best of the trained-on-VOC family) |
| BOWL (2025, arXiv 2504.17626) | OLN + learned background model | code licence not checked | - | as OLN | - | box AR@100 37.5 |
| **CutLER / VideoCutLER** (Wang et al., CVPR 2023) | Unsupervised: NormalizedCut on DINO features -> pseudo masks -> Cascade Mask R-CNN self-training | **Out**: CC BY-NC-SA 4.0 | yes | - | - | zero-shot (no labels) COCO val2017 AP50 21.9, AR@100 32.8 |
| FreeSOLO (NVlabs) | unsupervised SOLO | **Out**: NVIDIA source code licence (non-commercial) | - | - | - | below CutLER |
| TokenCut / LOST | DINO attention, one salient object per image | MIT (TokenCut) | - | - | - | single-object discovery, not a multi-object proposer |
| **OWLv2** (Minderer et al., NeurIPS 2023) | CLIP ViT with a box head on every patch, plus an **objectness head** trained in self-training on WebLI pseudo-boxes; image-only path needs no text | **Apache-2.0** (scenic; HF weights apache-2.0) | `google/owlv2-base-patch16(-ensemble)`, large-patch14 | Image path is a plain ViT + 2 MLPs: exports cleanly (done here) | measured below | no AR on VOC->non-VOC in the paper (objectness used to rank queries); measured below |
| **Grounding DINO** tiny / **MM-Grounding-DINO** tiny with "object." | Open-vocabulary DETR, generic word as prompt | **Apache-2.0** | `IDEA-Research/grounding-dino-tiny`, `openmmlab-community/mm_grounding_dino_tiny_*` | GroundingDINO-Edge project builds TRT engines | measured below | measured below |
| **OmDet-Turbo** (Om AI) | Real-time open-vocabulary DETR (Swin-T + ELA encoder), prompt "object" | **Apache-2.0** | `omlab/omdet-turbo-swin-tiny-hf` | Has a TRT path upstream (not tried here) | measured below | measured below |
| YOLO-World | Open-vocabulary YOLO, prompt "object" | **Out**: GPL-3.0 | - | - | - | - |
| YOLOE (prompt-free mode), Ultralytics, FastSAM | built-in vocabulary / segment everything | **Out**: AGPL-3.0 | - | - | - | - |
| DINO-X universal object prompt | "detect anything" prompt | API only, no weights | - | - | - | - |
| **SAM / SAM 2 automatic mask generator**; MobileSAM, EfficientSAM, EfficientViT-SAM | Grid of points (32x32) -> masks -> NMS on the host | **Apache-2.0** (SAM, SAM 2 code and weights; the light variants too) | yes | Encoder + decoder export; the grid + NMS is host work, 1000+ masks per image | encoder once, decoder per point batch; ~100s of ms with SAM-B | SAM paper: LVIS mask AR@1000 59.3 (ViTDet-H 63.0) |
| SAM3 point grid (this repo, `research/prompt_free/`) | SAM3 tracker on a 15x15 grid, 3 masks per point | SAM Licence (custom, not OSI) | - | built (parked) | 122 ms at 420, TRT | mask recall@0.5 0.62 raw on 200 COCO images (all classes) |
| **RT-DETR / D-FINE / RF-DETR / LW-DETR** trained with one class | Supervised class-agnostic DETR; generality comes from the training vocabulary (Objects365, LVIS, V3Det) | **Apache-2.0** (RT-DETR, D-FINE, RF-DETR) | COCO / O365 checkpoints (80 / 365 classes); no public class-agnostic one | Trivial, already ovd/1-shaped (boxes + score) | D-FINE-S ~3-4 ms TRT FP16 on a T4 class GPU | COCO-trained D-FINE-S measured below as a closed-set reference |
| Saliency (U2-Net, BASNet) | one foreground map | Apache-2.0 (U2-Net) | yes | yes | fast | not instance-level: no boxes per object; out of scope |

## Files

- `score.py`: class-less scoring of COCO-style json predictions (any detector, including the SAM3 learned-prompt runs).
- `run_hf.py`: eager FP16 runner for OWLv2 (objectness or text), Grounding DINO / MM-GDINO, OmDet-Turbo, D-FINE; writes the json and prints ms/image.
- `export_owlv2.py`: OWLv2 objectness -> ONNX (FP16) -> TensorRT engine + `manifest.json` (`ovd/1`, `baked`, `["object"]`, stretch input, values pixel/255, CLIP normalisation inside), and `eval` to score the engine on the same images.

## Sources

- OLN: Kim et al., "Learning Open-World Object Proposals without Learning to Classify", RA-L 2022, https://arxiv.org/abs/2108.06753, code https://github.com/mcahny/object_localization_network
- LDET: Saito et al., "Learning to Detect Every Thing in an Open World", ECCV 2022, https://github.com/ksaito-ut/openworld_ldet
- GGN: Wang et al., "Open-World Instance Segmentation: Exploiting Pseudo Ground Truth From Learned Pairwise Affinity", CVPR 2022, https://arxiv.org/abs/2204.06107, https://github.com/facebookresearch/Generic-Grouping
- UDOS: Kalluri et al., "Open-world Instance Segmentation: Top-down Learning with Bottom-up Supervision", https://arxiv.org/abs/2303.05503 (table 2: OLN / LDET / GGN / UDOS box and mask AR, inference times)
- GOOD: Huang et al., "GOOD: Exploring Geometric Cues for Detecting Objects in an Open World", ICLR 2023, https://arxiv.org/abs/2212.11720, https://github.com/autonomousvision/good
- BOWL: "Improving Open-World Object Localization by Discovering Background", https://arxiv.org/abs/2504.17626 (table 1: OLN 33.2, GGN 31.5, BOWL 37.5 AR_N@100)
- CutLER: Wang et al., "Cut and Learn for Unsupervised Object Detection and Instance Segmentation", CVPR 2023, https://arxiv.org/abs/2301.11320, https://github.com/facebookresearch/CutLER (licence CC BY-NC-SA 4.0)
- OWLv2: Minderer et al., "Scaling Open-Vocabulary Object Detection", NeurIPS 2023, https://arxiv.org/abs/2306.09683; weights https://huggingface.co/google/owlv2-base-patch16-ensemble
- Grounding DINO: https://github.com/IDEA-Research/GroundingDINO, https://huggingface.co/IDEA-Research/grounding-dino-tiny; MM-Grounding-DINO: https://huggingface.co/openmmlab-community/mm_grounding_dino_tiny_o365v1_goldg_v3det
- OmDet-Turbo: https://huggingface.co/omlab/omdet-turbo-swin-tiny-hf
- SAM: Kirillov et al., "Segment Anything", https://arxiv.org/abs/2304.02643 (object proposals, LVIS AR@1000); SAM 2 https://github.com/facebookresearch/sam2
- YOLO-World https://github.com/AILab-CVC/YOLO-World (GPL-3.0); YOLOE https://github.com/THU-MIG/yoloe (AGPL-3.0); FastSAM https://github.com/CASIA-IVA-Lab/FastSAM (AGPL-3.0); FreeSOLO https://github.com/NVlabs/FreeSOLO (NVIDIA licence)
- D-FINE https://github.com/Peterande/D-FINE, RT-DETR https://github.com/lyuwenyu/RT-DETR, RF-DETR https://github.com/roboflow/rf-detr (Apache-2.0)
