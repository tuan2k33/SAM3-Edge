"""Score research/aspect/run.py runs: COCO AP on the 16:9 crops (pycocotools, the 4 classes) and, against the reference run (stock 1008), per pair at
IoU >= 0.5 of the boxes >= 0.5: mean IoU, lost and invented (% of the reference boxes), by reference box width in 1008 pixels.

    .venv/bin/python research/aspect/score.py 1008s_n300 672_n300 1344x672_n300 [--ref 1008s_n300] [--csv]"""
import argparse, contextlib, csv, io, json, os
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="+")
ap.add_argument("--ref", default="1008s_n300")
ap.add_argument("--dir", default=os.path.join(ROOT, "output", "aspect"))
ap.add_argument("--csv", action="store_true")
a = ap.parse_args()
n = a.ref.rsplit("_n", 1)[1]
with contextlib.redirect_stdout(io.StringIO()):
    gt = COCO(os.path.join(a.dir, f"gt_n{n}.json"))
size = {i["id"]: (i["width"], i["height"]) for i in gt.dataset["images"]}
BINS = [(0, 32), (32, 64), (64, 128), (128, 1e9)]


def load(name):
    return np.load(os.path.join(a.dir, "dets", name + ".npz"))["dets"]


def coco_ap(d):
    res = [dict(image_id=int(r[0]), category_id=int(r[1]) + 1, bbox=[r[2] * size[int(r[0])][0], r[3] * size[int(r[0])][1],
                (r[4] - r[2]) * size[int(r[0])][0], (r[5] - r[3]) * size[int(r[0])][1]], score=float(r[6])) for r in d]
    with contextlib.redirect_stdout(io.StringIO()):
        e = COCOeval(gt, gt.loadRes(res), "bbox"); e.evaluate(); e.accumulate(); e.summarize()
    return e.stats[:6]


def iou(b, c):
    ix1, iy1 = np.maximum(b[0], c[:, 0]), np.maximum(b[1], c[:, 1]); ix2, iy2 = np.minimum(b[2], c[:, 2]), np.minimum(b[3], c[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((b[2] - b[0]) * (b[3] - b[1]) + (c[:, 2] - c[:, 0]) * (c[:, 3] - c[:, 1]) - inter, 1e-12)


def versus(ref, run):
    group = lambda d: {k: d[(d[:, 0] == k[0]) & (d[:, 1] == k[1]) & (d[:, 6] >= 0.5)] for k in {(r[0], r[1]) for r in d}}
    R, X = group(ref), group(run)
    stats = {b: [0, 0, []] for b in BINS}
    invented = 0
    for k in set(R) | set(X):
        r = R.get(k, np.zeros((0, 7))); x = X.get(k, np.zeros((0, 7)))
        r = r[np.argsort(-r[:, 6])]; used = np.zeros(len(x), bool)
        for b in r:
            w = (b[4] - b[2]) * 1008
            key = next(bb for bb in BINS if bb[0] <= w < bb[1])
            stats[key][0] += 1
            if len(x):
                ious = iou(b[2:6], x[:, 2:6]); ious[used] = 0; j = int(ious.argmax())
                if ious[j] >= 0.5:
                    used[j] = True; stats[key][2].append(ious[j]); continue
            stats[key][1] += 1
        invented += int((~used).sum())
    nref = sum(s[0] for s in stats.values())
    allious = [v for s in stats.values() for v in s[2]]
    return dict(nref=nref, iou=float(np.mean(allious)), lost=sum(s[1] for s in stats.values()) / nref, invented=invented / nref,
                bins={f"{b[0]}-{int(b[1]) if b[1] < 1e9 else ''}": (s[0], s[1] / max(s[0], 1), float(np.mean(s[2])) if s[2] else 0) for b, s in stats.items()})


ref = load(a.ref)
print(f"{'run':22s} {'AP':>6s} {'AP50':>6s} {'AP75':>6s} {'APs':>6s} {'APm':>6s} {'APl':>6s} | vs {a.ref}: {'IoU':>5s} {'lost':>6s} {'inv':>6s}  lost/IoU by 1008 width")
out = []
for name in a.runs:
    d = load(name); s = coco_ap(d); v = versus(ref, d)
    bins = "  ".join(f"{k}: {l:.0%}/{m:.3f}" for k, (c, l, m) in v["bins"].items())
    print(f"{name:22s} " + " ".join(f"{x:6.3f}" for x in s) + f" | {v['iou']:.3f} {v['lost']:6.1%} {v['invented']:6.1%}  {bins}")
    out.append([name, *[round(x, 4) for x in s], round(v["iou"], 4), round(v["lost"], 4), round(v["invented"], 4)])
if a.csv:
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "aspect.csv"); new = not os.path.exists(p)
    with open(p, "a", newline="") as f:
        w = csv.writer(f)
        if new: w.writerow(["run", "AP", "AP50", "AP75", "APs", "APm", "APl", "iou_vs_ref", "lost_vs_ref", "invented_vs_ref"])
        w.writerows(out)
