"""COCO AP of saved residual runs (output/box_residual/dets/*.npz) with pycocotools, on their own images and the four classes.

    .venv/bin/python research/box_fix/eval_gt.py 1008s_ship_n300 1008_ship_n300
"""
import argparse
import contextlib
import io
import json
import os

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLASSES = ["person", "car", "dog", "cup"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--dets", default=os.path.join(ROOT, "output", "box_residual", "dets"))
    ap.add_argument("--ann", default=os.path.join(ROOT, "test", "data", "coco", "instances_val2017.json"))
    a = ap.parse_args()
    with contextlib.redirect_stdout(io.StringIO()):
        gt = COCO(a.ann)
    cat = {c["name"]: c["id"] for c in gt.loadCats(gt.getCatIds())}
    cids = [cat[n] for n in CLASSES]
    print(f"{'run':24s} {'AP':>6s} {'AP50':>6s} {'AP75':>6s} {'APs':>6s} {'APm':>6s} {'APl':>6s}  AP50 " + " ".join(CLASSES))
    for name in a.runs:
        d = np.load(os.path.join(a.dets, name + ".npz"))
        ids, dets = d["image_ids"], d["dets"]
        res = []
        for i, k, x1, y1, x2, y2, s in dets:
            im = gt.imgs[int(ids[int(i)])]
            W, H = im["width"], im["height"]
            res.append(dict(image_id=int(ids[int(i)]), category_id=cids[int(k)], score=float(s),
                            bbox=[float(x1 * W), float(y1 * H), float((x2 - x1) * W), float((y2 - y1) * H)]))
        with contextlib.redirect_stdout(io.StringIO()):
            dt = gt.loadRes(res)
            ev = COCOeval(gt, dt, "bbox")
            ev.params.imgIds = [int(x) for x in ids]
            ev.params.catIds = cids
            ev.evaluate(); ev.accumulate(); ev.summarize()
        st = ev.stats
        pr = ev.eval["precision"][0, :, :, 0, 2]
        per = [float(np.mean(pr[:, c][pr[:, c] > -1])) for c in range(len(cids))]
        print(f"{name:24s} {st[0]:6.3f} {st[1]:6.3f} {st[2]:6.3f} {st[3]:6.3f} {st[4]:6.3f} {st[5]:6.3f}  " + " ".join(f"{p:.3f}" for p in per))


if __name__ == "__main__":
    main()
