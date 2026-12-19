"""Where a changed engine differs from a reference one (same imgsz and classes), on COCO val2017: side-by-side panels
(labels | reference | changed) of the images where the changed engine misses the most labelled objects the reference found, plus a few unchanged
images, and a histogram of the score change of the same object per class.
Panels: true positive green, false positive red, missed label yellow dashed, score on each box; in the changed panel, reference true positives that
fell under the threshold are orange with old->new score.

    python tools/vis.py weight/<reference>/sam3.engine weight/<changed>/sam3.engine --imgsz 420 --classes person [--vis person] [--n 1000] --out output/<dir>"""
import argparse, json, os, sys, zipfile
from collections import defaultdict

import cv2, numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "test"))
import golden

ap = argparse.ArgumentParser()
ap.add_argument("ref"); ap.add_argument("new")
ap.add_argument("--imgsz", type=int, default=420); ap.add_argument("--classes", nargs="+", default=["person"]); ap.add_argument("--vis", nargs="+")
ap.add_argument("--n", type=int, default=1000); ap.add_argument("--thr", type=float, default=0.5); ap.add_argument("--rows", type=int, default=8); ap.add_argument("--plain", type=int, default=2)
ap.add_argument("--width", type=int, default=560); ap.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco")); ap.add_argument("--out", required=True)
a = ap.parse_args()
T, S = a.thr, a.imgsz
os.makedirs(a.out, exist_ok=True)

ann = json.load(open(f"{a.coco}/instances_val2017.json"))
imgs = sorted(ann["images"], key=lambda i: i["id"])[:a.n]
z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
read = lambda n: cv2.imdecode(np.frombuffer(z.read("val2017/" + n), np.uint8), cv2.IMREAD_COLOR)
loaders = {im["file_name"]: (lambda n=im["file_name"]: read(n)) for im in imgs}
raw = {k: golden.run(p, S, loaders) for k, p in (("ref", a.ref), ("new", a.new))}


def nms(d, low=0.05):
    d = d[d[:, 4] >= low]; d = d[np.argsort(-d[:, 4])]; keep = []
    for r in d:
        if all(golden.iou(r, k) <= 0.6 for k in keep): keep.append(r)
    return keep


def match(dets, gts):
    used, tp = set(), {}
    for k, r in enumerate(dets):
        if r[4] < T: continue
        i, j = max(((golden.iou(r, g), j) for j, g in enumerate(gts) if j not in used), default=(0.0, -1))
        if i >= 0.5: used.add(j); tp[k] = j
    return tp


def dashed(img, p, q, color, t=2, step=8):
    (x1, y1), (x2, y2) = p, q
    for a_, b_ in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)), ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        n = max(1, int(np.hypot(b_[0] - a_[0], b_[1] - a_[1]) // step))
        for s in range(0, n, 2):
            u, v = s / n, min(1.0, (s + 1) / n)
            cv2.line(img, (int(a_[0] + (b_[0] - a_[0]) * u), int(a_[1] + (b_[1] - a_[1]) * u)), (int(a_[0] + (b_[0] - a_[0]) * v), int(a_[1] + (b_[1] - a_[1]) * v)), color, t)


def label(img, x, y, text, color):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    y = max(y, h + 2)
    cv2.rectangle(img, (x, y - h - 3), (x + w + 2, y), color, -1)
    cv2.putText(img, text, (x + 1, y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)


GREEN, RED, YELLOW, ORANGE, WHITE = (60, 200, 60), (40, 40, 230), (0, 220, 255), (0, 140, 255), (235, 235, 235)
stats, shifts, rows_by_cls = {}, {}, {}
for c in a.classes:
    slot = a.classes.index(c); cat = next(x["id"] for x in ann["categories"] if x["name"] == c)
    by_img = defaultdict(list)
    for x in ann["annotations"]:
        if x["category_id"] == cat: by_img[x["image_id"]].append(x)
    per = []
    ch, under, under_real, gone, new_n, invented = [], 0, 0, 0, 0, 0
    for im in imgs:
        name = im["file_name"]; f = np.array([im["width"] / S, im["height"] / S] * 2)
        gts = [np.array([x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]) / f for x in by_img[im["id"]] if not x["iscrowd"]]
        d = {k: nms(raw[k][name][raw[k][name][:, 5].round() == slot]) for k in raw}
        tp = {k: match(d[k], gts) for k in d}
        dropped = []
        for k, r in enumerate(d["ref"]):
            if r[4] < T: continue
            i, s, q = max(((golden.iou(r, q), q[4], q) for q in d["new"]), default=(0.0, 0.0, None), key=lambda t: t[0])
            if i >= 0.5:
                ch.append(s - r[4])
                if s < T:
                    under += 1
                    if k in tp["ref"]: under_real += 1; dropped.append((q, r[4], s))
            else: gone += 1
        for k, r in enumerate(d["new"]):
            if r[4] < T: continue
            if any(golden.iou(r, q) >= 0.5 and q[4] >= T for q in d["ref"]): continue
            new_n += 1
            if k not in tp["new"] and not any(golden.iou(r, q) >= 0.5 for q in d["ref"]): invented += 1
        lost = set(tp["ref"].values()) - set(tp["new"].values())
        per.append(dict(name=name, f=f, gts=gts, d=d, tp=tp, lost=len(lost), dropped=dropped, same=set(tp["ref"].values()) == set(tp["new"].values())))
    ch = np.array(ch); shifts[c] = ch
    stats[c] = dict(pairs=len(ch), mean=float(ch.mean()), median=float(np.median(ch)), p10=float(np.percentile(ch, 10)), worst=float(ch.min()),
                    under=under, under_real=under_real, gone=gone, new=new_n, invented=invented, lost_labels=int(sum(p["lost"] for p in per)))
    if a.vis and c in a.vis:
        top = sorted([p for p in per if p["lost"]], key=lambda p: -p["lost"])[:a.rows]
        plain = sorted([p for p in per if p["same"] and len(p["gts"]) >= 2], key=lambda p: -len(p["gts"]))[:a.plain]
        rows_by_cls[c] = top + plain

print(f"{len(imgs)} images, score threshold {T}; same object = reference box >= {T} and the best-IoU changed box (IoU >= 0.5)")
for c, s in stats.items():
    print(f"{c:>8}: same object {s['pairs']}: mean {s['mean']:+.3f} median {s['median']:+.3f} worst 10% {s['p10']:+.3f} worst {s['worst']:+.3f}; "
          f"under {T}: {s['under']} ({s['under_real']} labelled); gone {s['gone']}; new {s['new']} ({s['invented']} invented); labels lost {s['lost_labels']}")
json.dump(stats, open(os.path.join(a.out, "stats.json"), "w"), indent=1)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, len(a.classes), figsize=(3.2 * len(a.classes), 2.8), squeeze=False)
for ax, c in zip(axes[0], a.classes):
    ax.hist(np.clip(shifts[c], -0.6, 0.3), bins=np.linspace(-0.6, 0.3, 37), color="#4c72b0")
    ax.axvline(0, color="k", lw=0.8); ax.axvline(np.median(shifts[c]), color="#c44e52", lw=1, ls="--")
    ax.set_title(f"{c} (n={len(shifts[c])}, median {np.median(shifts[c]):+.3f})", fontsize=9); ax.set_xlabel("score change (changed - reference)", fontsize=8)
    ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "score_shift.png"), dpi=130)

tag = lambda p: os.path.basename(os.path.dirname(p))
sheet = []
for c, rows in rows_by_cls.items():
    for p in rows:
        img0 = read(p["name"]); H0, W0 = img0.shape[:2]; k = a.width / W0
        base = cv2.resize(img0, (a.width, int(H0 * k)))
        sc = lambda b: (np.array(b[:4]) * p["f"] * k).astype(int)
        panels = []
        g = base.copy()
        for b in p["gts"]:
            x1, y1, x2, y2 = sc(b); cv2.rectangle(g, (x1, y1), (x2, y2), WHITE, 2)
        panels.append((g, f"labels: {len(p['gts'])} {c}"))
        for key in ("ref", "new"):
            im = base.copy(); tp = p["tp"][key]; found = set(tp.values())
            for j, b in enumerate(p["gts"]):
                if j not in found:
                    x1, y1, x2, y2 = sc(b); dashed(im, (x1, y1), (x2, y2), YELLOW)
            if key == "new":
                for q, old, s in p["dropped"]:
                    x1, y1, x2, y2 = sc(q); cv2.rectangle(im, (x1, y1), (x2, y2), ORANGE, 2); label(im, x1, y1, f"{old:.2f}->{s:.2f}", ORANGE)
            nfp = 0
            for kk, r in enumerate(p["d"][key]):
                if r[4] < T: continue
                col = GREEN if kk in tp else RED; nfp += kk not in tp
                x1, y1, x2, y2 = sc(r); cv2.rectangle(im, (x1, y1), (x2, y2), col, 2); label(im, x1, y1, f"{r[4]:.2f}", col)
            extra = f", {len(p['dropped'])} under {T}" if key == "new" and p["dropped"] else ""
            panels.append((im, f"{tag(a.ref if key == 'ref' else a.new)}: TP {len(tp)} FP {nfp} miss {len(p['gts']) - len(tp)}{extra}"))
        out = []
        for im, head in panels:
            bar = np.full((26, im.shape[1], 3), 255, np.uint8)
            cv2.putText(bar, head, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
            out.append(np.vstack([bar, im]))
        row = np.hstack([np.pad(o, ((0, 0), (0, 6), (0, 0)), constant_values=255) for o in out])
        cv2.imwrite(os.path.join(a.out, f"rows_{c}_{p['name'][:-4]}.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 90])
        sheet.append(row)
if sheet:
    w = max(r.shape[1] for r in sheet)
    sh = np.vstack([np.pad(r, ((0, 8), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in sheet])
    k = min(1.0, 1800 / sh.shape[1])
    cv2.imwrite(os.path.join(a.out, "sheet.jpg"), cv2.resize(sh, (int(sh.shape[1] * k), int(sh.shape[0] * k))), [cv2.IMWRITE_JPEG_QUALITY, 85])
