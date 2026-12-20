"""Mask placement of the runs in research/mask_fix/runs/ against COCO ground truth and against the 1008 stock run, in a 420 x 420 frame.

Mask variants of one detection: full (mask logits before the 36 x 36 resize), m36 (the engine's 36 x 36 output resized to the frame), crop (what
nvdsparsebbox_sam3.cpp + nvdsosd draw: the cells floor(x1)..ceil(x2) of the 36 x 36 mask stretched into the box), box (m36 cut at the box: the
proposed parser crop). Prints the tables (summarised in research/NOTES.md section 12), writes vis/*.jpg next to this file.

    python research/mask_fix/analyze.py [--vis 8]"""
import argparse, json, os, zipfile
from collections import defaultdict

import cv2, numpy as np
from pycocotools import mask as mask_utils

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
COCO = os.path.join(ROOT, "test", "data", "coco")
CLASSES = ["person", "car", "dog", "cup"]
F = 420
M = 36
VARIANTS = ["full", "m36", "crop", "box"]
RUNS = [("1008", "stock"), ("1008", "fix"), ("700", "stock"), ("700", "fix"), ("420", "stock"), ("420", "fix"), ("1008", "stock_xattn"), ("420", "fix_xattn")]


def load_run(s, f):
    p = os.path.join(HERE, "runs", f"{s}_{f}.npz")
    if not os.path.exists(p): return None
    z = np.load(p)
    per = defaultdict(list)
    for i, iid in enumerate(z["image_id"]): per[int(iid)].append(i)
    return dict(z=z, per=per, m36=z["m36"].astype(np.float32), full=z["full"])


def variant(r, i, v):
    z = r["z"]
    if v == "full":
        return np.unpackbits(r["full"][i])[:F * F].reshape(F, F).astype(bool)
    m = r["m36"][i]
    x1, y1, x2, y2 = z["box"][i]
    if v == "m36":
        return cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR) > 0.5
    if v == "box":
        out = cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR) > 0.5
        keep = np.zeros_like(out)
        keep[int(np.floor(y1)):int(np.ceil(y2)), int(np.floor(x1)):int(np.ceil(x2))] = True
        return out & keep
    cx1, cy1 = max(0, int(x1 * M / F)), max(0, int(y1 * M / F))
    cx2, cy2 = min(M, int(np.ceil(x2 * M / F))), min(M, int(np.ceil(y2 * M / F)))
    out = np.zeros((F, F), bool)
    L, T, W, H = int(round(x1)), int(round(y1)), int(round(x2 - x1)), int(round(y2 - y1))
    if cx2 <= cx1 or cy2 <= cy1 or W <= 0 or H <= 0: return out
    patch = cv2.resize(m[cy1:cy2, cx1:cx2], (W, H), interpolation=cv2.INTER_LINEAR) > 0.5
    out[T:T + H, L:L + W] = patch[:F - T, :F - L]
    return out


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - ix * iy
    return ix * iy / u if u > 0 else 0


def match(boxes_a, cls_a, order_a, boxes_b, cls_b):
    used, out = set(), []
    for i in order_a:
        best, bj = 0.5, -1
        for j in range(len(boxes_b)):
            if j in used or cls_b[j] != cls_a[i]: continue
            v = box_iou(boxes_a[i], boxes_b[j])
            if v >= best: best, bj = v, j
        if bj >= 0: used.add(bj); out.append((i, bj))
    return out


def centroid(m):
    ys, xs = np.nonzero(m)
    return (xs.mean() + 0.5, ys.mean() + 0.5) if len(xs) else (np.nan, np.nan)


def extent_gaps(m, b):
    ys, xs = np.nonzero(m)
    if not len(xs): return [np.nan] * 4
    w, h = b[2] - b[0], b[3] - b[1]
    return [(xs.min() - b[0]) / w, (b[2] - xs.max() - 1) / w, (ys.min() - b[1]) / h, (b[3] - ys.max() - 1) / h]


def pair_stats(p, g, pb):
    inter, a_p, a_g = (p & g).sum(), p.sum(), g.sum()
    (px, py), (gx, gy) = centroid(p), centroid(g)
    w, h = pb[2] - pb[0], pb[3] - pb[1]
    return dict(iou=inter / max(1, a_p + a_g - inter), dx=(px - gx) / w, dy=(py - gy) / h, dxp=px - gx, dyp=py - gy, area=a_p / max(1, a_g),
                gaps=extent_gaps(p, pb))


def summarize(rows):
    if not rows: return None
    g = np.array([r["gaps"] for r in rows], float)
    return dict(n=len(rows), iou=np.mean([r["iou"] for r in rows]), dx=np.nanmedian([r["dx"] for r in rows]), dy=np.nanmedian([r["dy"] for r in rows]),
                dxp=np.nanmedian([r["dxp"] for r in rows]), dyp=np.nanmedian([r["dyp"] for r in rows]), area=np.median([r["area"] for r in rows]),
                gl=np.nanmedian(g[:, 0]), gr=np.nanmedian(g[:, 1]), gt=np.nanmedian(g[:, 2]), gb=np.nanmedian(g[:, 3]))


def main():
    a = argparse.ArgumentParser(); a.add_argument("--vis", type=int, default=8); a = a.parse_args()
    ann = json.load(open(f"{COCO}/instances_val2017.json"))
    cat = {c["id"]: CLASSES.index(c["name"]) for c in ann["categories"] if c["name"] in CLASSES}
    ims = {im["id"]: im for im in ann["images"]}
    by = defaultdict(list)
    for x in ann["annotations"]:
        if x["category_id"] in cat and not x["iscrowd"]: by[x["image_id"]].append(x)
    runs = {(s, f): load_run(s, f) for s, f in RUNS}
    runs = {k: v for k, v in runs.items() if v is not None}
    has = defaultdict(int)
    for x in ann["annotations"]:
        if x["category_id"] in cat: has[x["image_id"]] += 1
    ids = [i for i in sorted(ims) if has[i]][:200]
    gt_cache = {}

    def gts(iid):
        if iid not in gt_cache:
            im = ims[iid]; sx, sy = F / im["width"], F / im["height"]
            masks, boxes, cls = [], [], []
            for x in by[iid]:
                rle = mask_utils.frPyObjects(x["segmentation"], im["height"], im["width"]) if isinstance(x["segmentation"], list) else x["segmentation"]
                m = mask_utils.decode(mask_utils.merge(rle) if isinstance(rle, list) else rle).astype(np.float32)
                masks.append(cv2.resize(m, (F, F), interpolation=cv2.INTER_LINEAR) > 0.5)
                bx = x["bbox"]; boxes.append([bx[0] * sx, bx[1] * sy, (bx[0] + bx[2]) * sx, (bx[1] + bx[3]) * sy]); cls.append(cat[x["category_id"]])
            gt_cache[iid] = (masks, boxes, cls)
        return gt_cache[iid]

    vs_gt = {k: {v: [] for v in VARIANTS} for k in runs}
    gt_gap, box_off = [], {k: [] for k in runs}
    matched_gt = {k: defaultdict(dict) for k in runs}
    for iid in ids:
        gm, gb, gc = gts(iid)
        for g, b in zip(gm, gb): gt_gap.append(extent_gaps(g, b))
        for k, r in runs.items():
            idx = r["per"].get(iid, [])
            if not idx: continue
            z = r["z"]; boxes = z["box"][idx]; cls = z["cls"][idx]
            order = list(np.argsort(-z["score"][idx]))
            for i, j in match(boxes, cls, order, gb, gc):
                di = idx[i]; pb = boxes[i]
                matched_gt[k][iid][j] = di
                w, h = pb[2] - pb[0], pb[3] - pb[1]
                box_off[k].append(((pb[0] + pb[2] - gb[j][0] - gb[j][2]) / 2 / w, (pb[1] + pb[3] - gb[j][1] - gb[j][3]) / 2 / h, w / (gb[j][2] - gb[j][0]), h / (gb[j][3] - gb[j][1])))
                for v in VARIANTS:
                    vs_gt[k][v].append(pair_stats(variant(r, di, v), gm[j], pb))

    L = ["# Mask placement check (eager FP16, COCO val2017, first 200 images with person/car/dog/cup, 420 x 420 frame)", ""]
    L += ["Variants: `full` = mask logits before the 36x36 resize; `m36` = the engine's 36x36 output, image-wide, resized to the frame; "
          "`crop` = what the DeepStream parser + nvdsosd draw (cells floor(x1)..ceil(x2) stretched into the box); `box` = 36x36 image-wide cut at the box (proposed parser crop).", ""]
    L += ["dx, dy: median centroid offset (pred - GT) as a fraction of the predicted box (px in the 420 frame in brackets). area: median pred/GT area. "
          "gaps L/R/T/B: median distance from the predicted box edge to the mask extent, fraction of the box (GT masks vs GT boxes: "
          + "/".join(f"{x:.3f}" for x in np.nanmedian(np.array(gt_gap, float), 0)) + ").", ""]
    L += ["## Against COCO ground truth (pairs matched by box IoU >= 0.5)", "", "| run | variant | n | mask IoU | dx | dy | area | gaps L/R/T/B |", "|---|---|---|---|---|---|---|---|"]
    for k in runs:
        for v in VARIANTS:
            s = summarize(vs_gt[k][v])
            if s: L.append(f"| {k[0]} {k[1]} | {v} | {s['n']} | {s['iou']:.3f} | {s['dx']:+.3f} ({s['dxp']:+.1f}) | {s['dy']:+.3f} ({s['dyp']:+.1f}) | {s['area']:.3f} | "
                           f"{s['gl']:.3f}/{s['gr']:.3f}/{s['gt']:.3f}/{s['gb']:.3f} |")
    L += ["", "Box vs GT box (same pairs): median centre offset dx, dy (fraction of the predicted box), width and height ratio.", "", "| run | dx | dy | w ratio | h ratio |", "|---|---|---|---|---|"]
    for k in runs:
        o = np.array(box_off[k]); L.append(f"| {k[0]} {k[1]} | {np.median(o[:, 0]):+.3f} | {np.median(o[:, 1]):+.3f} | {np.median(o[:, 2]):.3f} | {np.median(o[:, 3]):.3f} |")

    common = [(iid, j) for iid in ids for j in range(len(gts(iid)[0])) if all(j in matched_gt[k][iid] for k in runs)]
    sizes = {(iid, j): np.sqrt((gts(iid)[1][j][2] - gts(iid)[1][j][0]) * (gts(iid)[1][j][3] - gts(iid)[1][j][1])) for iid, j in common}
    buckets = [("all", 0, 1e9), ("small < 24 px", 0, 24), ("medium 24-64 px", 24, 64), ("large > 64 px", 64, 1e9)]
    L += ["", f"## Same GT instances, matched in every run ({len(common)}): mask IoU vs GT by GT box size (sqrt area, px of the 420 frame)", "",
          "| run | variant | " + " | ".join(f"{b[0]}" for b in buckets) + " | area all |", "|---|---|" + "---|" * (len(buckets) + 1)]
    for k in runs:
        r = runs[k]
        for v in VARIANTS:
            cells = []
            for name, lo, hi in buckets:
                sel = [(iid, j) for iid, j in common if lo <= sizes[(iid, j)] < hi]
                ious = [pair_stats(variant(r, matched_gt[k][iid][j], v), gts(iid)[0][j], r["z"]["box"][matched_gt[k][iid][j]])["iou"] for iid, j in sel]
                cells.append(f"{np.mean(ious):.3f} (n {len(ious)})" if ious else "-")
            ar = [pair_stats(variant(r, matched_gt[k][iid][j], v), gts(iid)[0][j], r["z"]["box"][matched_gt[k][iid][j]])["area"] for iid, j in common]
            L.append(f"| {k[0]} {k[1]} | {v} | " + " | ".join(cells) + f" | {np.median(ar):.3f} |")

    ref = ("1008", "stock")
    if ref in runs:
        L += ["", "## Against 1008 stock (same object: detections matched by box IoU >= 0.5, same class)", "",
              "dx, dy as a fraction of the 1008 stock box; area = run / 1008 stock.", "", "| run | variant | n | mask IoU vs 1008 stock | dx | dy | area |", "|---|---|---|---|---|---|---|"]
        R = runs[ref]
        for k in runs:
            if k == ref: continue
            r = runs[k]; rows = {v: [] for v in VARIANTS}
            for iid in ids:
                ia, ib = r["per"].get(iid, []), R["per"].get(iid, [])
                if not ia or not ib: continue
                za, zb = r["z"], R["z"]
                for i, j in match(za["box"][ia], za["cls"][ia], list(np.argsort(-za["score"][ia])), zb["box"][ib], zb["cls"][ib]):
                    for v in VARIANTS:
                        rows[v].append(pair_stats(variant(r, ia[i], v), variant(R, ib[j], v), zb["box"][ib[j]]))
            for v in VARIANTS:
                s = summarize(rows[v])
                if s: L.append(f"| {k[0]} {k[1]} | {v} | {s['n']} | {s['iou']:.3f} | {s['dx']:+.3f} ({s['dxp']:+.1f}) | {s['dy']:+.3f} ({s['dyp']:+.1f}) | {s['area']:.3f} |")
    print("\n".join(L))

    if a.vis and ref in runs and ("420", "fix") in runs:
        os.makedirs(os.path.join(HERE, "vis"), exist_ok=True)
        z = zipfile.ZipFile(f"{COCO}/val2017.zip")
        common = [i for i in ids if len(matched_gt[ref][i]) and len(matched_gt[("420", "fix")][i])]
        for f in os.listdir(os.path.join(HERE, "vis")): os.remove(os.path.join(HERE, "vis", f))
        side = lambda i, j: np.sqrt((gts(i)[1][j][2] - gts(i)[1][j][0]) * (gts(i)[1][j][3] - gts(i)[1][j][1]))
        mid = sorted(common, key=lambda i: -sum(1 for j in matched_gt[ref][i] if 30 <= side(i, j) < 120))
        pick = mid[:a.vis]
        panels = [(ref, "full"), (ref, "crop"), (("420", "fix"), "full"), (("420", "fix"), "crop"), (("420", "stock"), "crop")]
        for iid in pick:
            img = cv2.resize(cv2.imdecode(np.frombuffer(z.read("val2017/" + ims[iid]["file_name"]), np.uint8), cv2.IMREAD_COLOR), (F, F))
            gm = gts(iid)[0]
            row = []
            for k, v in panels:
                if k not in runs: continue
                r = runs[k]; c = img.copy()
                for di in r["per"].get(iid, []):
                    m = variant(r, di, v)
                    c[m] = (0.5 * c[m] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
                    x1, y1, x2, y2 = r["z"]["box"][di].astype(int)
                    cv2.rectangle(c, (x1, y1), (x2, y2), (0, 255, 255), 1)
                for g in gm:
                    cnt, _ = cv2.findContours(g.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
                    cv2.drawContours(c, cnt, -1, (0, 255, 0), 1)
                cv2.putText(c, f"{k[0]} {k[1]} {v}", (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                row.append(c)
            cv2.imwrite(os.path.join(HERE, "vis", f"{iid:012d}.jpg"), np.hstack(row))
        print("vis:", pick)


main()
