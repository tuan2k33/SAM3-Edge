"""Reduced-imgsz runs against the stock 1008 model's own detections (CPU; reads output/box_residual/dets/<run>.npz from residual.py).

Every 1008 detection with score >= 0.5 is paired with the best-IoU unused detection of the same class and image from the run (score >= 0.5, IoU >= 0.5),
1008 detections in score order. Lost = 1008 detections with no pair (lost_low: of those, the ones the run still has at a score in [0.05, 0.5)); invented =
run detections >= 0.5 with no pair. Per pair: the deltas run - 1008 of x1, y1, x2, y2, centre x/y, width, height, in % of the 1008 box (x quantities of
its width, y of its height) and in pixels of the 1008 frame (the image normalised to 1008 x 1008); bias = mean and median of the signed delta, scatter = std
and p90 of |delta|; mean IoU to the 1008 box; score change of the pair. Bins by the 1008 box width in 1008 pixels (a 1008 cell is 14 px).

    python research/box_fix/residual_vs1008.py [--ref 1008s_ship_n300] [--runs 420_ship_n300 ...] [--aspect] [--csv]
--csv appends the numbers to research/box_fix/residual_vs1008.csv (long format: one row per run, bin and quantity)."""
import argparse, csv, glob, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..", "..")
ap = argparse.ArgumentParser()
ap.add_argument("--ref", default="1008s_ship_n300")
ap.add_argument("--runs", nargs="*")
ap.add_argument("--dets", default=os.path.join(ROOT, "output", "box_residual", "dets"))
ap.add_argument("--aspect", action="store_true", help="also split by the image aspect (landscape w/h >= 1.2, portrait <= 0.83)")
ap.add_argument("--csv", action="store_true")
a = ap.parse_args()

BINS = [(0, 32), (32, 64), (64, 128), (128, 256), (256, 1e9)]
Q = ["x1", "y1", "x2", "y2", "cx", "cy", "w", "h"]


def load(name):
    z = np.load(os.path.join(a.dets, name + ".npz"))
    d = z["dets"]
    out = {}
    for row in d:
        out.setdefault((int(row[0]), int(row[1])), []).append(row[2:])
    return {k: np.array(v) for k, v in out.items()}, int(z["size"])


def iou(a_, b):
    ix1, iy1 = np.maximum(a_[0], b[:, 0]), np.maximum(a_[1], b[:, 1])
    ix2, iy2 = np.minimum(a_[2], b[:, 2]), np.minimum(a_[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    return inter / np.maximum((a_[2] - a_[0]) * (a_[3] - a_[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter, 1e-12)


def match(ref, run):
    pairs, lost, inv = [], [], []
    for key in set(ref) | set(run):
        r = ref.get(key, np.zeros((0, 5))); r = r[r[:, 4] >= 0.5]; r = r[np.argsort(-r[:, 4])]
        allv = run.get(key, np.zeros((0, 5))); v = allv[allv[:, 4] >= 0.5]; low = allv[allv[:, 4] < 0.5]
        used = set()
        for rb in r:
            s = iou(rb, v[:, :4]) if len(v) else np.zeros(0)
            order = [j for j in np.argsort(-s) if j not in used]
            if order and s[order[0]] >= 0.5:
                j = order[0]; used.add(j); pairs.append((key, rb, v[j], s[j]))
            else:
                lost.append((rb, bool(len(low)) and bool((iou(rb, low[:, :4]) >= 0.5).any())))
        inv += [v[j] for j in range(len(v)) if j not in used]
    return pairs, lost, inv


def deltas(R, V):
    rw, rh = R[:, 2] - R[:, 0], R[:, 3] - R[:, 1]
    d = np.stack([V[:, 0] - R[:, 0], V[:, 1] - R[:, 1], V[:, 2] - R[:, 2], V[:, 3] - R[:, 3],
                  (V[:, 0] + V[:, 2] - R[:, 0] - R[:, 2]) / 2, (V[:, 1] + V[:, 3] - R[:, 1] - R[:, 3]) / 2,
                  (V[:, 2] - V[:, 0]) - rw, (V[:, 3] - V[:, 1]) - rh], 1)
    norm = np.stack([rw, rh, rw, rh, rw, rh, rw, rh], 1)
    return 100 * d / norm, d * 1008


aspect = {}
if a.aspect:
    import json
    ann = json.load(open(os.path.join(ROOT, "test", "data", "coco", "instances_val2017.json")))
    aspect = {im["id"]: im["width"] / im["height"] for im in ann["images"]}

ref, _ = load(a.ref)
names = a.runs or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.dets, "*.npz")) if os.path.basename(p)[:-4] != a.ref)
rows = []
for name in names:
    run, size = load(name)
    ids = np.load(os.path.join(a.dets, name + ".npz"))["image_ids"]
    pairs, lost, inv = match(ref, run)
    R = np.array([p[1][:4] for p in pairs]); V = np.array([p[2][:4] for p in pairs])
    I = np.array([p[3] for p in pairs]); dS = np.array([p[2][4] - p[1][4] for p in pairs])
    pct, px = deltas(R, V)
    rw = (R[:, 2] - R[:, 0]) * 1008
    lw = np.array([(l[0][2] - l[0][0]) * 1008 for l in lost]); ll = np.array([l[1] for l in lost])
    iw = np.array([(x[2] - x[0]) * 1008 for x in inv])
    nref = len(pairs) + len(lost)
    groups = [("all", np.ones(len(pairs), bool), (0, 1e9))] + [(f"{lo}-{hi if hi < 1e9 else ''}", (rw >= lo) & (rw < hi), (lo, hi)) for lo, hi in BINS]
    if a.aspect:
        asp = np.array([aspect[int(ids[p[0][0]])] for p in pairs])
        groups += [("landscape", asp >= 1.2, None), ("square", (asp > 0.83) & (asp < 1.2), None), ("portrait", asp <= 0.83, None)]
    print(f"\n{name} (grid {size // 14}) vs {a.ref}: 1008 objects {nref}, lost {len(lost) / nref:.1%} (of which still there under 0.5: {ll.mean() if len(ll) else 0:.0%}), "
          f"invented {len(inv)} ({len(inv) / max(len(pairs) + len(inv), 1):.1%}), score change {dS.mean():+.3f}")
    print("  bin        n   lost   IoU  |  w% mean/med  std  p90 |  h% mean/med  std  p90 | cx% mean  cy% mean | x1 px  x2 px  y1 px  y2 px (mean) | w px std")
    for lab, m, rng in groups:
        if not m.any():
            continue
        lost_bin = ((lw >= rng[0]) & (lw < rng[1])).sum() if rng and len(lw) else 0
        lost_share = lost_bin / (m.sum() + lost_bin) if rng else float("nan")
        st = {q: dict(mean=pct[m, i].mean(), median=np.median(pct[m, i]), std=pct[m, i].std(), p90=np.percentile(np.abs(pct[m, i]), 90),
                      mean_px=px[m, i].mean(), median_px=np.median(px[m, i]), std_px=px[m, i].std(), p90_px=np.percentile(np.abs(px[m, i]), 90))
              for i, q in enumerate(Q)}
        print(f"  {lab:9s} {m.sum():4d} {lost_share:6.1%} {I[m].mean():.3f} | {st['w']['mean']:+6.2f} {st['w']['median']:+6.2f} {st['w']['std']:5.1f} {st['w']['p90']:5.1f} |"
              f" {st['h']['mean']:+6.2f} {st['h']['median']:+6.2f} {st['h']['std']:5.1f} {st['h']['p90']:5.1f} | {st['cx']['mean']:+6.2f} {st['cy']['mean']:+6.2f} |"
              f" {st['x1']['mean_px']:+5.1f} {st['x2']['mean_px']:+6.1f} {st['y1']['mean_px']:+6.1f} {st['y2']['mean_px']:+6.1f} | {st['w']['std_px']:5.1f}")
        for q in Q:
            rows.append(dict(run=name, ref=a.ref, grid=size // 14, bin=lab, n=int(m.sum()), lost=round(lost_share, 4) if rng else "",
                             invented=len(inv) if lab == "all" else "", miou=round(float(I[m].mean()), 4), dscore=round(float(dS[m].mean()), 4), q=q,
                             **{k: round(float(v), 3) for k, v in st[q].items()}))
if a.csv:
    path = os.path.join(HERE, "residual_vs1008.csv"); new = not os.path.exists(path)
    with open(path, "a", newline="") as fh:
        cw = csv.DictWriter(fh, list(rows[0])); new and cw.writeheader(); cw.writerows(rows)
