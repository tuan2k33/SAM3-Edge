#!/usr/bin/env python3
"""Clutter metrics and the containment post-process for class-less detections (research/NOTES.md section 4). Reads the dets_*.json files of
learn_prompt.py eval (500 val2017 images, top 100, xywh in original pixels), no GPU:

    .venv/bin/python research/prompt_free/clutter.py all_t8 noacc_t8 --post 0.8:0.5 0.9:0.25 n:n:0.003 0.9:0.25:0.003   (t:r:minarea, n = off)

Per prompt (and per post-process t:r = suppress a detection whose intersection / own area >= t inside a higher-scoring one while its area is
<= r x that one's): box recall at IoU 0.5 (all / VOC / non-VOC / the five accessory classes), AP@0.5, detections per image at score >= 0.15 and
>= 0.3 with the share matched to a GT box (IoU >= 0.5), the share that is "part-like" (unmatched, intersection / own area >= 0.8 with some GT box)
and the rest.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import learn_prompt as L

ACC = ("backpack", "umbrella", "handbag", "tie", "suitcase")


def xyxy(b):
    return np.array([[x[0], x[1], x[0] + x[2], x[1] + x[3]] for x in b], np.float64).reshape(-1, 4)


def inter_area(a, b):
    lt, rb = np.maximum(a[:, None, :2], b[None, :, :2]), np.minimum(a[:, None, 2:], b[None, :, 2:])
    return np.clip(rb - lt, 0, None).prod(-1)


def area(a):
    return np.clip(a[:, 2] - a[:, 0], 0, None) * np.clip(a[:, 3] - a[:, 1], 0, None)


def iou(a, b):
    i = inter_area(a, b)
    return i / np.maximum(area(a)[:, None] + area(b)[None] - i, 1e-9)


def post(d, t, r):
    if t is None or len(d) == 0:
        return d
    b = xyxy([x["bbox"] for x in d])
    ar = area(b)
    inter = inter_area(b, b)
    order = np.argsort([-x["score"] for x in d], kind="stable")
    rank = np.empty(len(d), int)
    rank[order] = np.arange(len(d))
    keep = np.ones(len(d), bool)
    for i in range(len(d)):
        for j in range(len(d)):
            if i != j and rank[j] < rank[i] and inter[i, j] / max(ar[i], 1e-9) >= t and ar[i] <= r * ar[j]:
                keep[i] = False
                break
    return [x for x, k in zip(d, keep) if k]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--post", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--json", default=os.path.join(L.OUT, "clutter.json"))
    a = ap.parse_args()
    ann = json.load(open(f"{L.COCO}/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = sorted(ann["images"], key=lambda i: i["id"])[:a.n]
    by = defaultdict(list)
    for x in ann["annotations"]:
        by[x["image_id"]].append(x)
    settings = [(None, None, None)]
    for sp in a.post:
        v = [None if x == "n" else float(x) for x in sp.split(":")] + [None]
        settings.append((v[0], v[1], v[2]))
    results = {}
    for nm in a.names:
        dets = defaultdict(list)
        for d in json.load(open(os.path.join(L.OUT, f"dets_{nm}_420_n{a.n}.json"))):
            dets[d["image_id"]].append(d)
        for t, r, mn in settings:
            tag = nm + ("" if t is None else f" +contain {t}:{r}") + ("" if mn is None else f" +minarea {mn}")
            st = []
            acc = defaultdict(int)
            ndet = {0.15: 0, 0.3: 0}
            cls = {0.15: np.zeros(3), 0.3: np.zeros(3)}
            hit = defaultdict(int)
            tot = defaultdict(int)
            for im in imgs:
                gts = [x for x in by[im["id"]] if not x["iscrowd"] and x["area"] > 0]
                crowd = [x for x in by[im["id"]] if x["iscrowd"]]
                ds = post(sorted(dets[im["id"]], key=lambda x: -x["score"]), t, r)
                if mn is not None:
                    ds = [d for d in ds if d["bbox"][2] * d["bbox"][3] / (im["width"] * im["height"]) >= mn]
                gb, cb = xyxy([g["bbox"] for g in gts]), xyxy([g["bbox"] for g in crowd])
                db = xyxy([d["bbox"] for d in ds])
                sc = np.array([d["score"] for d in ds])
                m = iou(db, gb) if len(ds) and len(gts) else np.zeros((len(ds), len(gts)))
                ioa = inter_area(db, gb) / np.maximum(area(db), 1e-9)[:, None] if len(ds) and len(gts) else np.zeros((len(ds), len(gts)))
                cioa = (inter_area(db, cb) / np.maximum(area(db), 1e-9)[:, None]).max(1) if len(ds) and len(cb) else np.zeros(len(ds))
                cats = [names[g["category_id"]] for g in gts]
                best = m.max(0) if len(ds) else np.zeros(len(gts))
                best15 = m[sc >= 0.15].max(0) if (sc >= 0.15).any() and len(gts) else np.zeros(len(gts))
                for k, c in enumerate(cats):
                    fr = gts[k]["area"] / (im["width"] * im["height"])
                    for grp in ("small" if fr < 0.01 else "medium" if fr < 0.1 else "large", "all", "voc" if c in L.VOC else "nonvoc", "acc" if c in ACC else "nonacc"):
                        tot[grp] += 1
                        hit[grp] += int(best[k] >= 0.5)
                        hit[grp + "15"] += int(best15[k] >= 0.5)
                for thr in (0.15, 0.3):
                    sel = sc >= thr
                    ndet[thr] += int(sel.sum())
                    if sel.any() and len(gts):
                        matched = (m[sel] >= 0.5).any(1)
                        part = ~matched & (ioa[sel] >= 0.8).any(1)
                    else:
                        matched = np.zeros(int(sel.sum()), bool)
                        part = np.zeros(int(sel.sum()), bool)
                    cls[thr] += [matched.sum(), part.sum(), (~matched & ~part).sum()]
                st.append(dict(score=sc, biou=m, in_crowd=cioa >= 0.5, cats=cats, area=[x["area"] / (im["width"] * im["height"]) for x in gts]))
            groups = {"all": lambda c, ar: True, "voc": lambda c, ar: c in L.VOC, "nonvoc": lambda c, ar: c not in L.VOC}
            ap50 = L.greedy(st, "biou", groups)
            row = dict(recall={g: round(hit[g] / max(tot[g], 1), 3) for g in ("all", "voc", "nonvoc", "acc", "nonacc", "small", "medium", "large")}, recall_at_0_15=round(hit["all15"] / max(tot["all"], 1), 3),
                       acc_at_0_15=round(hit["acc15"] / max(tot["acc"], 1), 3), nonacc_at_0_15=round(hit["nonacc15"] / max(tot["nonacc"], 1), 3), ap50=ap50["all"])
            for thr in (0.15, 0.3):
                row[f"dets_{thr}"] = round(ndet[thr] / len(imgs), 1)
                s = cls[thr] / max(cls[thr].sum(), 1)
                row[f"shares_{thr}"] = dict(matched=round(float(s[0]), 2), part=round(float(s[1]), 2), other=round(float(s[2]), 2))
            results[tag] = row
            print(f"{tag}: R all/voc/nonvoc/acc/nonacc {row['recall']['all']}/{row['recall']['voc']}/{row['recall']['nonvoc']}/{row['recall']['acc']}/{row['recall']['nonacc']} "
                  f"AP {row['ap50']} | by size s/m/l {row['recall']['small']}/{row['recall']['medium']}/{row['recall']['large']} | R@0.15 all/acc/nonacc {row['recall_at_0_15']}/{row['acc_at_0_15']}/{row['nonacc_at_0_15']} | 0.15: {row['dets_0.15']} {row['shares_0.15']} | 0.3: {row['dets_0.3']} {row['shares_0.3']}", flush=True)
    json.dump(results, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
