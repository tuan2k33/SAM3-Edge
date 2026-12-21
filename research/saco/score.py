"""Scores output/saco/dets/<run>.npz against SA-Co/Gold SA-1B annotators a (GT): positive micro F1 at box IoU 0.5 (score >= 0.5, greedy per pair),
image-level MCC, cgF1 = 100 x F1 x MCC, class-agnostic AP50 averaged over positive pairs, false-positive rate on negative pairs; by phrase length.
--human scores annotator b against a (score 1) on the same pairs.

    python research/saco/score.py 1008_n997 672_n997 [--human]  ->  output/saco/scores.csv"""
import argparse, collections, csv, json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*")
ap.add_argument("--human", action="store_true")
ap.add_argument("--data", default=os.path.join(ROOT, "test", "data", "saco_gold"))
ap.add_argument("--dets", default=os.path.join(ROOT, "output", "saco", "dets"))
ap.add_argument("--out", default=os.path.join(ROOT, "output", "saco", "scores.csv"))
args = ap.parse_args()


def load(tag):
    d = json.load(open(os.path.join(args.data, f"gold_sa1b_merged_{tag}_release_test.json")))
    g = collections.defaultdict(list)
    for x in d["annotations"]:
        b = x["bbox"]
        g[x["image_id"]].append([b[0], b[1], b[0] + b[2], b[1] + b[3]])
    return d, g


ann, gt_a = load("a")
meta = {p["id"]: p for p in ann["images"]}


def iou(a, b):
    ix1, iy1 = np.maximum(a[0], b[:, 0]), np.maximum(a[1], b[:, 1])
    ix2, iy2 = np.minimum(a[2], b[:, 2]), np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter, 1e-12)


def ap50(d, g):
    order = np.argsort(-d[:, 4]); used = set(); tp = []
    for r in d[order]:
        s = iou(r, g); s = [(s[j], j) for j in range(len(g)) if j not in used]
        best = max(s, default=(0, -1))
        if best[0] >= 0.5:
            used.add(best[1]); tp.append(1)
        else:
            tp.append(0)
    tp = np.cumsum(tp); n = np.arange(1, len(tp) + 1)
    prec, rec = tp / n, tp / len(g)
    mono = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * mono))


def evaluate(dets, ids):
    stats = collections.defaultdict(lambda: collections.Counter())
    aps = collections.defaultdict(list)
    for i, pid in enumerate(ids):
        m = meta[pid]; W, H = m["width"], m["height"]; sc = np.array([W, H, W, H], np.float64)
        g = np.array(gt_a.get(pid, []), np.float64).reshape(-1, 4) * sc
        d = dets.get(i, np.zeros((0, 5)))
        p = d[d[:, 4] >= 0.5]; p = p[np.argsort(-p[:, 4])]
        pp = np.c_[p[:, :4] * sc, p[:, 4]] if len(p) else np.zeros((0, 5))
        tp, used = 0, set()
        for r in pp:
            if not len(g):
                break
            s = iou(r, g); s = [(s[j], j) for j in range(len(g)) if j not in used]
            best = max(s, default=(0, -1))
            if best[0] >= 0.5:
                used.add(best[1]); tp += 1
        nw = len(m["text_input"].split())
        for key in ("all", f"{nw}w" if nw < 4 else "4+w"):
            c = stats[key]
            if len(g):
                c["pos"] += 1; c["tp"] += tp; c["fp"] += len(pp) - tp; c["fn"] += len(g) - tp
                c["pred_pos"] += len(pp) > 0
                dd = np.c_[d[:, :4] * sc, d[:, 4]] if len(d) else np.zeros((0, 5))
                aps[key].append(ap50(dd, g) if len(dd) else 0.0)
            else:
                c["neg"] += 1; c["neg_fp"] += len(pp) > 0; c["neg_boxes"] += len(pp)
    rows = []
    for key in ["all", "1w", "2w", "3w", "4+w"]:
        c = stats[key]
        TP, FP, FN = c["tp"], c["fp"], c["fn"]
        f1 = 2 * TP / max(2 * TP + FP + FN, 1)
        tpi, fni, fpi, tni = c["pred_pos"], c["pos"] - c["pred_pos"], c["neg_fp"], c["neg"] - c["neg_fp"]
        den = np.sqrt(float(tpi + fpi) * (tpi + fni) * (tni + fpi) * (tni + fni))
        mcc = (tpi * tni - fpi * fni) / den if den else 0.0
        rows.append(dict(subset=key, pos=c["pos"], neg=c["neg"], f1=round(f1, 4), mcc=round(mcc, 4), cgf1=round(100 * f1 * mcc, 2),
                         ap50=round(float(np.mean(aps[key])), 4), fpr_neg=round(c["neg_fp"] / max(c["neg"], 1), 4),
                         boxes_per_neg=round(c["neg_boxes"] / max(c["neg"], 1), 3), tp=TP, fp=FP, fn=FN))
    return rows


out = []
for name in args.runs:
    z = np.load(os.path.join(args.dets, name + ".npz"))
    dets = collections.defaultdict(list)
    for r in z["dets"]:
        dets[int(r[0])].append(r[2:])
    dets = {k: np.array(v, np.float64) for k, v in dets.items()}
    out += [dict(run=name, **r) for r in evaluate(dets, z["image_ids"])]
if args.human:
    _, gt_b = load("b")
    ids = np.load(os.path.join(args.dets, args.runs[0] + ".npz"))["image_ids"] if args.runs else [p["id"] for p in ann["images"]]
    dets = {i: np.c_[np.array(gt_b[pid], np.float64).reshape(-1, 4), np.ones(len(gt_b[pid]))] for i, pid in enumerate(ids) if pid in gt_b}
    out += [dict(run="human_b", **r) for r in evaluate(dets, ids)]
cols = list(out[0])
print(" ".join(f"{c:>9s}" for c in cols))
for r in out:
    print(" ".join(f"{str(r[c]):>9s}" for c in cols))
os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w", newline="") as fh:
    cw = csv.DictWriter(fh, cols); cw.writeheader(); cw.writerows(out)
