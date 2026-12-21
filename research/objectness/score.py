"""Class-less box scoring of COCO-style json predictions on the first N COCO val2017 images.

Every prediction and ground-truth box is one class "object". Subsets: all 80 classes, the 20 PASCAL VOC
classes (seen) and the 60 others (unseen); ground truth of the other subset is ignored (crowd), so a box on
a seen object is not a false positive of the unseen AP. Metrics: recall at IoU 0.5 with 100 boxes, AR@10,
AR@100 (IoU 0.5:0.95), class-less AP@0.5 (100 boxes).

    .venv/bin/python research/objectness/score.py output/objectness/*.json [--n 500] [--csv out.csv]
"""
import argparse, contextlib, copy, io, json, os
import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VOC = {"airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", "chair", "cow", "dining table", "dog",
       "horse", "motorcycle", "person", "potted plant", "sheep", "couch", "train", "tv"}


def load_gt(path, n):
    ann = json.load(open(path))
    imgs = sorted(ann["images"], key=lambda i: i["id"])[:n]
    ids = {i["id"] for i in imgs}
    seen = {c["id"] for c in ann["categories"] if c["name"] in VOC}
    assert len(seen) == 20
    anns = [a for a in ann["annotations"] if a["image_id"] in ids]
    return imgs, anns, seen


def make_gt(imgs, anns, keep):
    out = []
    for a in anns:
        b = dict(a); b["category_id"] = 1
        b["iscrowd"] = int(a["iscrowd"] or not keep(a))
        out.append(b)
    d = {"images": imgs, "annotations": out, "categories": [{"id": 1, "name": "object"}]}
    c = COCO()
    c.dataset = d
    with contextlib.redirect_stdout(io.StringIO()): c.createIndex()
    return c, sum(1 for a in out if not a["iscrowd"])


def load_pred(path, ids, top=100):
    p = json.load(open(path))
    if isinstance(p, dict): p = p.get("predictions", p.get("detections", []))
    by = {}
    for d in p:
        if d["image_id"] in ids: by.setdefault(d["image_id"], []).append(d)
    out = []
    for k, v in by.items():
        v.sort(key=lambda d: -d["score"])
        for d in v[:top]:
            out.append({"image_id": k, "category_id": 1, "bbox": [float(x) for x in d["bbox"]], "score": float(d["score"])})
    return out, len(by)


def evaluate(gt, dets):
    if not dets: return dict(R50=0.0, AR10=0.0, AR100=0.0, AP50=0.0)
    with contextlib.redirect_stdout(io.StringIO()):
        dt = gt.loadRes(copy.deepcopy(dets))
        e = COCOeval(gt, dt, "bbox")
        e.params.maxDets = [10, 100]
        e.evaluate(); e.accumulate()
    r = e.eval["recall"][:, 0, 0, :]
    pr = e.eval["precision"][0, :, 0, 0, 1]
    ar = lambda m: float(np.mean(r[:, m][r[:, m] > -1])) if (r[:, m] > -1).any() else 0.0
    return dict(R50=float(r[0, 1]), AR10=ar(0), AR100=ar(1), AP50=float(np.mean(pr[pr > -1])) if (pr > -1).any() else 0.0)


def top_breakdown(dets, anns, k=10):
    by_gt = {}
    for a in anns:
        x, y, w, h = a["bbox"]; by_gt.setdefault(a["image_id"], []).append([x, y, x + w, y + h])
    by_dt = {}
    for d in dets: by_dt.setdefault(d["image_id"], []).append(d)
    n = hit = part = cover = 0
    for i, ds in by_dt.items():
        g = np.array(by_gt.get(i, np.zeros((0, 4))), dtype=float).reshape(-1, 4)
        for d in sorted(ds, key=lambda d: -d["score"])[:k]:
            x, y, w, h = d["bbox"]; b = np.array([x, y, x + w, y + h]); n += 1
            if not len(g): continue
            iw = np.clip(np.minimum(b[2], g[:, 2]) - np.maximum(b[0], g[:, 0]), 0, None)
            ih = np.clip(np.minimum(b[3], g[:, 3]) - np.maximum(b[1], g[:, 1]), 0, None)
            inter = iw * ih; ab = max(w * h, 1e-6); ag = (g[:, 2] - g[:, 0]) * (g[:, 3] - g[:, 1])
            iou = inter / (ab + ag - inter)
            if iou.max() >= 0.5: hit += 1
            elif (inter / ab).max() >= 0.8: part += 1
            elif (inter / np.maximum(ag, 1e-6)).max() >= 0.8: cover += 1
    other = n - hit - part - cover
    return f"top-{k} boxes: {hit / n:.2f} on a labelled object (IoU>=0.5), {part / n:.2f} inside one (part), {cover / n:.2f} around one (group), {other / n:.2f} elsewhere (unlabelled thing or background)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("preds", nargs="+")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco", "instances_val2017.json"))
    ap.add_argument("--csv")
    ap.add_argument("--top", type=int, default=0, help="also break the best K boxes per image down by what they cover")
    a = ap.parse_args()
    imgs, anns, seen = load_gt(a.coco, a.n)
    ids = {i["id"] for i in imgs}
    subsets = {"all": lambda x: True, "seen": lambda x: x["category_id"] in seen, "unseen": lambda x: x["category_id"] not in seen}
    gts = {k: make_gt(imgs, anns, f) for k, f in subsets.items()}
    print(f"{len(imgs)} images; instances all {gts['all'][1]}, seen (VOC) {gts['seen'][1]}, unseen (non-VOC) {gts['unseen'][1]}")
    head = "pred,images,boxes_per_img," + ",".join(f"{s}_{m}" for s in subsets for m in ("R50", "AR10", "AR100", "AP50"))
    rows = [head]
    print(f"{'prediction':40s} {'img':>4s} {'box/img':>7s} | " + " | ".join(f"{s:^27s}" for s in subsets))
    print(f"{'':40s} {'':4s} {'':7s} | " + " | ".join("R@.5  AR10  AR100 AP50" for _ in subsets))
    for p in a.preds:
        dets, n_img = load_pred(p, ids)
        res = {s: evaluate(gts[s][0], dets) for s in subsets}
        name = os.path.relpath(p, ROOT)
        bpi = len(dets) / max(1, len(imgs))
        print(f"{name[-40:]:40s} {n_img:4d} {bpi:7.1f} | " + " | ".join(" ".join(f"{res[s][m]:.3f}" for m in ("R50", "AR10", "AR100", "AP50")) for s in subsets))
        if a.top: print("    " + top_breakdown(dets, anns, a.top))
        rows.append(f"{name},{n_img},{bpi:.1f}," + ",".join(f"{res[s][m]:.4f}" for s in subsets for m in ("R50", "AR10", "AR100", "AP50")))
    if a.csv:
        open(a.csv, "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
