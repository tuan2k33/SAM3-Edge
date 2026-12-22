"""Compare engines, or eager research runs, on COCO val2017.

  engines  baked TensorRT engines on the same images, any imgsz (S or WxH): every engine's boxes are rescaled to a 420 x 420 frame (label widths and
           buckets in pixels of a 420 image). Against the ground truth (crowd regions ignored): recall and precision at --thr, AP@0.5, width/height
           error and IoU of the matched boxes, recall by label width. Against the first engine, box by box (same object = IoU >= 0.5): score change
           of the same object (mean, median, worst 10%, how many fall under --thr or are gone) and new boxes over --thr (a real object, a box the
           reference had with a lower score, or an invented one). An ovd/2 text folder (weight/sam3_672_text4) runs with its text encoder on --classes (up to its slots). --classes: the engines' baked class list, --cls: the one to evaluate (default the
           first). --boot B: paired bootstrap over images, 95% interval of the AP@0.5 difference of each engine minus the first.
  runs     the same paired bootstrap between research/window/patch_size.py results: a <run>.json with its <run>.rows.npz next to it, or the name of
           a run of 2026-12 (research/window/patch_size.csv, per-image rows in research/window/patch_size_rows.npz).

    python tools/compare.py engines [672:]weight/<reference>/sam3.engine [1008x672:]weight/<changed>/sam3.engine [--imgsz 672] [--n 300] [--thr 0.5] [--boot 1000]
    python tools/compare.py runs 448_p14_-_shipped_w32_raw_mask_gone_n1000 output/patch_size/<other>.json [--boot 1000]"""
import argparse, csv, json, os, sys, zipfile
from collections import defaultdict

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WINDOW = os.path.join(ROOT, "research", "window")
T, REF = 0.5, 420
BUCKETS = [(0, 14), (14, 28), (28, 56), (56, 112), (112, 1e9)]


def ap_of(rows, ngt):
    rows = sorted(rows, key=lambda t: -t[0]); tp = np.cumsum([t for _, t in rows]); n = np.arange(1, len(rows) + 1)
    prec, rec = tp / n, tp / max(ngt, 1)
    mono = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.sum(np.diff(np.concatenate([[0], rec])) * mono))


def whole(pi, names, idx):
    return ap_of([t for i in idx for t in pi[names[i]][0]], sum(pi[names[i]][1] for i in idx))


def boot_ci(base, other, names, b):
    rng = np.random.default_rng(0); diffs = []
    for _ in range(b):
        idx = rng.integers(0, len(names), len(names))
        diffs.append(whole(other, names, idx) - whole(base, names, idx))
    return float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def load_run(p):
    if os.path.exists(p):
        r = json.load(open(p)); z = np.load(p.replace(".json", ".rows.npz"))
    else:
        run = os.path.basename(p).removesuffix(".json")
        r = next((dict(row) for row in csv.DictReader(open(os.path.join(WINDOW, "patch_size.csv"))) if row["run"] == run), None)
        assert r is not None, f"{p}: no such file, and no run {run!r} in research/window/patch_size.csv"
        r["ap50"] = float(r["ap50"])
        allz = np.load(os.path.join(WINDOW, "patch_size_rows.npz"))
        assert f"{run}:image_id" in allz, f"{run} has no per-image rows (only the n1000 runs kept them)"
        z = {k: allz[f"{run}:{k}"] for k in ("image_id", "ngt", "img", "score", "tp")}
    per = {int(i): [[], int(g)] for i, g in zip(z["image_id"], z["ngt"])}
    for i, sc, t in zip(z["img"], z["score"], z["tp"]): per[int(z["image_id"][i])][0].append((float(sc), int(t)))
    r["per_img"] = per
    return r


def cmd_runs(a):
    runs = [load_run(p) for p in a.runs]
    base = runs[0]["per_img"]; names = sorted(base)
    assert all(sorted(r["per_img"]) == names for r in runs), "runs cover different images"
    full = np.arange(len(names))
    print(f"{len(names)} images, reference {os.path.basename(a.runs[0])}: AP@0.5 {whole(base, names, full):.3f}")
    for p, r in zip(a.runs[1:], runs[1:]):
        lo, hi = boot_ci(base, r["per_img"], names, a.boot)
        d = whole(r["per_img"], names, full) - whole(base, names, full)
        print(f"  {os.path.basename(p)}: AP@0.5 {r['ap50']:.3f}, minus reference {d:+.3f}, paired bootstrap 95% [{lo:+.3f}, {hi:+.3f}]")


def cmd_engines(a):
    global T
    import cv2, trt_run
    T = a.thr
    ann = json.load(open(f"{a.coco}/instances_val2017.json"))
    CLS = a.cls or a.classes[0]; SLOT = a.classes.index(CLS)
    CAT = next(c["id"] for c in ann["categories"] if c["name"] == CLS)
    by_img = defaultdict(list)
    for x in ann["annotations"]:
        if x["category_id"] == CAT: by_img[x["image_id"]].append(x)
    imgs = sorted(ann["images"], key=lambda i: i["id"])[:a.n]
    z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
    loaders = {im["file_name"]: (lambda n=im["file_name"]: cv2.imdecode(np.frombuffer(z.read("val2017/" + n), np.uint8), cv2.IMREAD_COLOR)) for im in imgs}
    GT, CROWD = {}, {}
    for im in imgs:
        box = lambda x: np.array([x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]]) * np.array([REF / im["width"], REF / im["height"]] * 2)
        GT[im["file_name"]] = [box(x) for x in by_img[im["id"]] if not x["iscrowd"]]
        CROWD[im["file_name"]] = [box(x) for x in by_img[im["id"]] if x["iscrowd"]]

    def nms(d, low=0.05):
        d = d[d[:, 4] >= low]; d = d[np.argsort(-d[:, 4])]; keep = []
        for r in d:
            if all(trt_run.iou(r, k) <= 0.6 for k in keep): keep.append(r)
        return keep


    def in_crowd(r, crowds):
        for c in crowds:
            w, h = min(r[2], c[2]) - max(r[0], c[0]), min(r[3], c[3]) - max(r[1], c[1])
            if max(w, 0) * max(h, 0) >= 0.5 * (r[2] - r[0]) * (r[3] - r[1]): return True
        return False


    def evaluate(dets):
        rows, ngt, pairs, tp_ids = [], 0, [], set()
        per_img = {}
        for name, keep in dets.items():
            used = set(); ngt += len(GT[name]); start = len(rows)
            for k, r in enumerate(keep):
                c = [(trt_run.iou(r, g), j) for j, g in enumerate(GT[name]) if j not in used]
                i, j = max(c, default=(0.0, -1))
                if i >= 0.5:
                    used.add(j); rows.append((r[4], 1)); tp_ids.add((name, k))
                    if r[4] >= T: pairs.append((GT[name][j], r[:4], i))
                elif not in_crowd(r, CROWD[name]): rows.append((r[4], 0))
            per_img[name] = (rows[start:], len(GT[name]))
        rows.sort(key=lambda t: -t[0]); tp = np.cumsum([t for _, t in rows]); n = np.arange(1, len(rows) + 1)
        prec, rec = tp / n, tp / max(ngt, 1)
        mono = np.maximum.accumulate(prec[::-1])[::-1]
        apv = float(np.sum(np.diff(np.concatenate([[0], rec])) * mono))
        at = sum(1 for s, _ in rows if s >= T)
        res = dict(ngt=ngt, tp=int(tp[at - 1]) if at else 0, at=at, recall=float(tp[at - 1] / ngt) if at else 0.0,
                   precision=float(tp[at - 1] / at) if at else 0.0, ap50=apv)
        g = np.array([p[0] for p in pairs]); q = np.array([p[1] for p in pairs]); iou = np.array([p[2] for p in pairs])
        gw, gh = g[:, 2] - g[:, 0], g[:, 3] - g[:, 1]
        ew, eh = (q[:, 2] - q[:, 0]) / gw - 1, (q[:, 3] - q[:, 1]) / gh - 1
        big = gw * gh >= 0.02 * REF * REF
        res.update(pairs=len(pairs), werr=float(ew.mean()), herr=float(eh.mean()), miou=float(iou.mean()),
                   werr_big=float(ew[big].mean()), herr_big=float(eh[big].mean()), miou_big=float(iou[big].mean()))
        allw = np.array([g[2] - g[0] for v in GT.values() for g in v])
        res["buckets"] = []
        for lo, hi in BUCKETS:
            m = (gw >= lo) & (gw < hi)
            res["buckets"].append(dict(lo=lo, hi=hi, ngt=int(((allw >= lo) & (allw < hi)).sum()), found=int(m.sum()),
                                       werr=float(ew[m].mean()) if m.any() else None, miou=float(iou[m].mean()) if m.any() else None))
        res["per_img"] = per_img
        return res, tp_ids


    def versus(ref, new, tp_ids, ref_tp):
        d_old, d_new, gone, gone_real, under_real = [], [], 0, 0, 0
        for name in ref:
            for k, row in enumerate(ref[name]):
                if row[4] < T: continue
                i, s = max(((trt_run.iou(row, q), q[4]) for q in new[name]), default=(0.0, 0.0))
                if i >= 0.5: d_old.append(row[4]); d_new.append(s); under_real += s < T and (name, k) in ref_tp
                else: gone += 1; gone_real += (name, k) in ref_tp
        d_old, d_new = np.array(d_old), np.array(d_new); ch = d_new - d_old
        real = promoted = invented = 0
        for name in ref:
            for k, row in enumerate(new[name]):
                if row[4] < T: continue
                best = max(((trt_run.iou(row, q), q[4]) for q in ref[name]), default=(0.0, 0.0))
                if best[0] >= 0.5 and best[1] >= T: continue
                if (name, k) in tp_ids: real += 1
                elif best[0] >= 0.5: promoted += 1
                elif not in_crowd(row, CROWD[name]): invented += 1
        return dict(n_ref=len(ch) + gone, mean=float(ch.mean()), median=float(np.median(ch)), p10=float(np.percentile(ch, 10)), worst=float(ch.min()),
                    under=int((d_new < T).sum()), under_frac=float((d_new < T).mean()), under_real=int(under_real), gone=gone, gone_real=gone_real, new=real + promoted + invented, new_real=real,
                    new_promoted=promoted, new_invented=invented)

    specs = [e.split(":", 1) if ":" in e else (a.imgsz, e) for e in a.engines]
    res, tps = {}, {}
    for S, path in specs:
        W, H = trt_run.wh(S); f = np.array([REF / W, REF / H] * 2)
        raw = trt_run.run(path, S, loaders, a.classes)
        res[path] = {n: nms(np.concatenate([d[:, :4] * f, d[:, 4:]], 1)[d[:, 5].round() == SLOT]) for n, d in raw.items()}
    out = {}
    print(f"{len(imgs)} images, {sum(map(len, GT.values()))} labelled {CLS}, score threshold {T}, boxes in a {REF} frame\n")
    for S, path in specs:
        r, tp_ids = evaluate(res[path]); tps[path] = tp_ids
        if path != specs[0][1]: r["vs_ref"] = versus(res[specs[0][1]], res[path], tp_ids, tps[specs[0][1]])
        out[f"{S}:{path}"] = r
        if a.boot and path != specs[0][1]:
            base = out[f"{specs[0][0]}:{specs[0][1]}"]
            lo, hi = boot_ci(base["per_img"], r["per_img"], list(GT), a.boot)
            r["boot"] = dict(n=a.boot, diff=float(r["ap50"] - base["ap50"]), lo=lo, hi=hi)
        print(f"{S} {os.path.basename(path.rstrip('/')) if os.path.isdir(path) else os.path.basename(os.path.dirname(path))}")
        print(f"  recall {r['recall']:.3f} ({r['tp']}/{r['ngt']})  precision {r['precision']:.3f} ({r['at'] - r['tp']} wrong of {r['at']})  AP@0.5 {r['ap50']:.3f}")
        print(f"  matched {r['pairs']}: width {r['werr']:+.1%} height {r['herr']:+.1%} IoU {r['miou']:.3f} | >=2%: width {r['werr_big']:+.1%} height {r['herr_big']:+.1%} IoU {r['miou_big']:.3f}")
        print("  by label width: " + "  ".join(f"{q['lo']}-{q['hi'] if q['hi'] < 1e8 else ''}: {q['found']}/{q['ngt']} "
                                               + (f"{q['werr']:+.0%} {q['miou']:.2f}" if q['werr'] is not None else "-") for q in r["buckets"]))
        if "vs_ref" in r:
            v = r["vs_ref"]
            print(f"  same object ({v['n_ref']} ref boxes): mean {v['mean']:+.3f} median {v['median']:+.3f} worst 10% {v['p10']:+.3f} worst {v['worst']:+.3f}; "
                  f"under {T}: {v['under']} ({v['under_frac']:.1%}, {v['under_real']} labelled); gone {v['gone']} ({v['gone_real']} labelled)")
            print(f"  new boxes {v['new']}: {v['new_real']} real, {v['new_promoted']} ref had lower (no label), {v['new_invented']} invented")
        if "boot" in r:
            print(f"  AP@0.5 minus the reference: {r['boot']['diff']:+.3f}, paired bootstrap 95% [{r['boot']['lo']:+.3f}, {r['boot']['hi']:+.3f}] ({r['boot']['n']} resamples)")
    for r in out.values(): r.pop("per_img", None)
    if a.json: json.dump(out, open(a.json, "w"), indent=1)



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("engines")
    e.add_argument("engines", nargs="+", help="[imgsz:]path; the first is the reference")
    e.add_argument("--imgsz", default="672", help="S or WxH, for engines given without imgsz:")
    e.add_argument("--n", type=int, default=300); e.add_argument("--thr", type=float, default=0.5)
    e.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
    e.add_argument("--json"); e.add_argument("--classes", nargs="+", default=["person"]); e.add_argument("--cls"); e.add_argument("--boot", type=int, default=0)
    r = sub.add_parser("runs")
    r.add_argument("runs", nargs="+"); r.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    {"engines": cmd_engines, "runs": cmd_runs}[a.cmd](a)


if __name__ == "__main__":
    main()
