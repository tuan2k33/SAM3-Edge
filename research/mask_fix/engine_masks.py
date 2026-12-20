"""Masks of set-classes `person` engines against COCO ground truth, through the old and the new DeepStream parser crop (both re-implemented here
exactly as in nvdsparsebbox_sam3.cpp, then resized into the box like nvdsosd). Same images as run.py (first 200 of COCO val2017 holding
person/car/dog/cup), score >= 0.3, per-class NMS 0.6, pairs matched by box IoU >= 0.5, all in the S x S frame.

    python research/mask_fix/engine_masks.py <engine without prompt_cross_attn> weight/sam3_420_set-classes_person/sam3.engine

Variants: m36 = the 36 x 36 image-wide mask resized to the frame; old = cells floor(x1)..ceil(x2) stretched into the box (parser before 2026-12-20);
new = the 36 x 36 mask resampled bilinearly over the exact box at ceil(box size in cells x f), then stretched into the box; the parser since
2026-12-20 is new_x2 (MASK_OVERSAMPLE = 2: +0.014 IoU over x1, x4 and the box size in pixels add 0.002)."""
import json, os, sys, types, zipfile
from collections import defaultdict

import cv2, numpy as np, tensorrt as trt, torch
from pycocotools import mask as mask_utils

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
COCO = os.path.join(ROOT, "test", "data", "coco")
A = types.ModuleType("analyze")
A.__file__ = os.path.join(HERE, "analyze.py")
src = open(os.path.join(HERE, "analyze.py")).read().replace("\nmain()\n", "\n")
exec(compile(src, "analyze.py", "exec"), A.__dict__)


def nms(b, s, thr=0.6):
    keep = []
    for i in np.argsort(-s):
        if all(A.box_iou(b[i], b[j]) <= thr for j in keep): keep.append(i)
    return keep


def paste(patch, box, F):
    out = np.zeros((F, F), bool)
    x1, y1, x2, y2 = box
    L, T, W, H = int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))
    if W <= 0 or H <= 0 or patch.size == 0: return out
    p = cv2.resize(patch.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    out[T:T + H, L:L + W] = p[:F - T, :F - L]
    return out


def old_crop(m, box, F):
    M = m.shape[0]
    x1, y1, x2, y2 = box
    cx1, cy1 = max(0, int(x1 * M / F)), max(0, int(y1 * M / F))
    cx2, cy2 = min(M, int(np.ceil(x2 * M / F))), min(M, int(np.ceil(y2 * M / F)))
    if cx2 <= cx1 or cy2 <= cy1: return np.zeros((F, F), bool)
    return paste(m[cy1:cy2, cx1:cx2], box, F)


def new_crop(m, box, F, f=1):
    M = m.shape[0]
    x1, y1, x2, y2 = box
    bx, by, bw, bh = x1 * M / F, y1 * M / F, (x2 - x1) * M / F, (y2 - y1) * M / F
    ow, oh = max(1, int(np.ceil(bw * f - 1e-3))), max(1, int(np.ceil(bh * f - 1e-3)))
    u = bx + (np.arange(ow) + 0.5) * bw / ow - 0.5
    v = by + (np.arange(oh) + 0.5) * bh / oh - 0.5
    i, j = np.floor(u).astype(int), np.floor(v).astype(int)
    fx, fy = u - i, v - j
    x0, x1_, y0, y1_ = np.clip(i, 0, M - 1), np.clip(i + 1, 0, M - 1), np.clip(j, 0, M - 1), np.clip(j + 1, 0, M - 1)
    top = m[y0][:, x0] * (1 - fx) + m[y0][:, x1_] * fx
    bot = m[y1_][:, x0] * (1 - fx) + m[y1_][:, x1_] * fx
    return paste(top * (1 - fy[:, None]) + bot * fy[:, None], box, F)


def run_engine(path, ims, z, S):
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("pixel_values", (1, 3, S, S))
    bufs = {n: torch.zeros(tuple(ctx.get_tensor_shape(n)), dtype=torch.float16, device="cuda") for n in ("detections", "masks")}
    out = {}
    for im in ims:
        bgr = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        x = torch.from_numpy((cv2.cvtColor(cv2.resize(bgr, (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None].contiguous().cuda()
        ctx.set_tensor_address("pixel_values", x.data_ptr())
        for n, t in bufs.items(): ctx.set_tensor_address(n, t.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream); torch.cuda.synchronize()
        det = bufs["detections"][0].float().cpu().numpy(); mk = bufs["masks"][0].float().cpu().numpy()
        sel = np.where(det[:, 4] >= 0.3)[0]
        sel = sel[nms(det[sel, :4], det[sel, 4])] if len(sel) else sel
        out[im["id"]] = (det[sel], mk[sel])
    del ctx, eng
    return out


def main():
    engines = sys.argv[1:]
    S = F = 420
    ann = json.load(open(f"{COCO}/instances_val2017.json"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    has = defaultdict(int)
    for x in ann["annotations"]:
        if cats[x["category_id"]] in A.CLASSES: has[x["image_id"]] += 1
    ims = [im for im in sorted(ann["images"], key=lambda i: i["id"]) if has[im["id"]]][:200]
    by = defaultdict(list)
    for x in ann["annotations"]:
        if cats[x["category_id"]] == "person" and not x["iscrowd"]: by[x["image_id"]].append(x)
    z = zipfile.ZipFile(f"{COCO}/val2017.zip")
    res = {e: run_engine(e, ims, z, S) for e in engines}
    rows = {(e, v): [] for e in engines for v in ("m36", "old", "new", "new_x2", "new_x4", "new_px")}
    for im in ims:
        sx, sy = F / im["width"], F / im["height"]
        gm, gb = [], []
        for x in by[im["id"]]:
            rle = mask_utils.frPyObjects(x["segmentation"], im["height"], im["width"]) if isinstance(x["segmentation"], list) else x["segmentation"]
            m = mask_utils.decode(mask_utils.merge(rle) if isinstance(rle, list) else rle).astype(np.float32)
            gm.append(cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR) > 0.5)
            b = x["bbox"]; gb.append([b[0] * sx, b[1] * sy, (b[0] + b[2]) * sx, (b[1] + b[3]) * sy])
        for e in engines:
            det, mk = res[e][im["id"]]
            if not len(det) or not gm: continue
            boxes = det[:, :4] * F / S
            for i, j in A.match(boxes, np.zeros(len(det), int), list(np.argsort(-det[:, 4])), gb, [0] * len(gb)):
                pb = boxes[i]
                for v, f in (("m36", lambda m, b, F: cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR) > 0.5), ("old", old_crop), ("new", new_crop),
                             ("new_x2", lambda m, b, F: new_crop(m, b, F, 2)), ("new_x4", lambda m, b, F: new_crop(m, b, F, 4)),
                             ("new_px", lambda m, b, F: new_crop(m, b, F, F / m.shape[0]))):
                    rows[(e, v)].append(A.pair_stats(f(mk[i], pb, F), gm[j], pb))
    print(f"| engine | variant | n | mask IoU | area pred/GT | dx | dy |\n|---|---|---|---|---|---|---|")
    for (e, v), r in rows.items():
        s = A.summarize(r)
        print(f"| {os.path.basename(os.path.dirname(e))} | {v} | {s['n']} | {s['iou']:.3f} | {s['area']:.3f} | {s['dx']:+.3f} | {s['dy']:+.3f} |")


main()
