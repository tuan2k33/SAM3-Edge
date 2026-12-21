#!/usr/bin/env python3
"""Training-free class-agnostic text embeddings for the SAM3 detector (research/NOTES.md section 5, "Probe"): what the learned prompt is closest to
among real words, and whether averaging / concatenating / adding class-name embeddings (in the [32,256] space after the text encoder) gets near it.

  prep   encode the word lists and the tokenizer words with the text encoder, nearest words to all_t8 / voc_t8, cache val2017 ViT features
         -> output/prompt_free_learned/probe/{emb.pt,nearest.json,feat_val_420.npy}
  eval   build the constructions, score them on a dev split (last 300 cached train2017 images, never in the learned prompts' training) and
         the best ones plus the baselines on the first 500 val2017 images (same protocol as learn_prompt.py eval)
         -> output/prompt_free_learned/probe/{dev.json,eval.json}

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock timeout 1800 .venv/bin/python research/prompt_free/probe_prompt.py prep
    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock timeout 3000 .venv/bin/python research/prompt_free/probe_prompt.py eval
"""
import argparse
import glob
import json
import os
import sys
import time
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import learn_prompt as LP
import probe_vocab as V

OUT = os.path.join(LP.OUT, "probe")
S = 420
VOC = LP.VOC


def coco_names():
    ann = json.load(open(f"{LP.COCO}/instances_val2017.json"))
    return [c["name"] for c in ann["categories"]], ann


def encode(model, proc, texts, bs=256):
    fs, ms = [], []
    for i in range(0, len(texts), bs):
        inp = proc.tokenizer(texts[i:i + bs], return_tensors="pt", padding="max_length", max_length=32, truncation=True)
        with torch.no_grad():
            o = model.get_text_features(input_ids=inp["input_ids"].cuda(), attention_mask=inp["attention_mask"].cuda()).pooler_output
        fs.append(o.half().cpu())
        ms.append(inp["attention_mask"].bool())
    return torch.cat(fs), torch.cat(ms)


def sims(F_, M, tf, tm):
    cand = F.normalize(F_.float(), dim=-1)
    t = F.normalize(tf[tm].float(), dim=-1)
    pooled = F.normalize((F_.float() * M[..., None]).sum(1) / M.sum(1, keepdim=True), dim=-1)
    tp = F.normalize(tf[tm].float().mean(0), dim=-1)
    cos_pool = pooled @ tp
    s = torch.einsum("ntd,kd->ntk", cand, t)
    s_t2c = s.masked_fill(~M[..., None], -2).max(1).values.mean(1)
    s_c2t = (s.max(2).values * M).sum(1) / M.sum(1)
    return cos_pool, 0.5 * (s_t2c + s_c2t)


def cmd_prep(a):
    os.makedirs(OUT, exist_ok=True)
    names, ann = coco_names()
    curated = []
    seen = set()
    for t in names + list(VOC) + V.OBJECTS + V.STUFF + V.GENERIC + V.PHRASES:
        if t not in seen:
            seen.add(t); curated.append(t)
    E, model, proc, wr = LP.load_model(S)
    tok = proc.tokenizer
    words = sorted({w[:-4] for w in tok.get_vocab() if w.endswith("</w>") and w[:-4].isalpha() and w[:-4].isascii() and len(w) > 6 and w[:-4].islower()} - seen)
    print(f"{len(curated)} curated, {len(words)} tokenizer words", flush=True)
    targets = {}
    for n in ("all_t8", "voc_t8"):
        d = torch.load(os.path.join(LP.OUT, n + ".pt"))
        targets[n] = (d["text_features"][0].float().cuda(), d["text_mask"][0].cuda())
    Fc, Mc = encode(model, proc, curated)
    torch.save(dict(texts=curated, feats=Fc, masks=Mc), os.path.join(OUT, "emb.pt"))
    res = {}
    allt = curated + words
    t0 = time.time()
    scores = {n: [[], []] for n in targets}
    for i in range(0, len(allt), 2048):
        Fb, Mb = encode(model, proc, allt[i:i + 2048])
        Fb, Mb = Fb.cuda(), Mb.cuda()
        for n, (tf, tm) in targets.items():
            cp, tw = sims(Fb, Mb, tf, tm)
            scores[n][0].append(cp.cpu()); scores[n][1].append(tw.cpu())
        print(f"{i + 2048}/{len(allt)} {time.time() - t0:.0f}s", flush=True)
    for n in targets:
        for k, m in enumerate(("cos_mean_pooled", "token_match")):
            sc = torch.cat(scores[n][k])
            order = sc.argsort(descending=True)
            rank = {allt[j]: r + 1 for r, j in enumerate(order.tolist()) if allt[j] in ("object", "thing", "objects", "item", "everything")}
            res[f"{n}/{m}"] = dict(top20=[(allt[j], round(float(sc[j]), 4)) for j in order[:20].tolist()],
                                    top20_curated=[(allt[j], round(float(sc[j]), 4)) for j in order.tolist() if j < len(curated)][:20],
                                    rank_of=rank, n=len(allt))
            print(n, m, res[f"{n}/{m}"], flush=True)
    json.dump(res, open(os.path.join(OUT, "nearest.json"), "w"), indent=1)
    del model.text_encoder
    torch.cuda.empty_cache()
    ann_v = json.load(open(f"{LP.COCO}/instances_val2017.json"))
    imgs = sorted(ann_v["images"], key=lambda i: i["id"])[:500]
    z = zipfile.ZipFile(f"{LP.COCO}/val2017.zip")
    out = None
    for i, im in enumerate(imgs):
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        with torch.no_grad():
            f2 = wr.vision_enc(LP.pixels(img, S).half())[0][0]
        if out is None:
            out = np.zeros((len(imgs),) + tuple(f2.shape), np.float16)
        out[i] = f2.cpu().numpy()
    np.save(os.path.join(OUT, "feat_val_420.npy"), out)
    print("val features", out.shape)


class Bench:
    def __init__(self, wr, feats, gts, nms=0.7):
        self.wr, self.feats, self.gts, self.nms = wr, feats, gts, nms
        self.pos = wr.vision_enc.fpn_pos_2

    def dets(self, x, tf, tm):
        P = tf.shape[0]
        xx = x[None].expand(P, *x.shape)
        with torch.no_grad():
            boxes, logits, _, _, presence = self.wr.decoder(xx, self.pos.expand(P, -1, -1, -1), tf, tm)
        sc = logits.float().sigmoid() * presence.float().sigmoid()
        bx = boxes.float().clamp(0, 1) * S
        idx = torch.arange(P, device=bx.device)[:, None].expand(P, bx.shape[1])
        keep = torchvision.ops.batched_nms(bx.reshape(-1, 4), sc.reshape(-1), idx.reshape(-1), self.nms)
        pk = idx.reshape(-1)[keep]
        out = []
        for p in range(P):
            k = keep[pk == p][:100]
            out.append((bx.reshape(-1, 4)[k], sc.reshape(-1)[k]))
        return out

    def run(self, prompts, full, chunk=24):
        names = list(prompts)
        stats = {n: [] for n in names}
        counts = {n: defaultdict(list) for n in names}
        t0 = time.time()
        for ii, g in enumerate(self.gts):
            x = torch.from_numpy(np.asarray(self.feats[ii])).cuda()
            for c in range(0, len(names), chunk):
                part = names[c:c + chunk]
                tf = torch.stack([prompts[n][0] for n in part]).half().cuda()
                tm = torch.stack([prompts[n][1] for n in part]).bool().cuda()
                for n, (bx, sc) in zip(part, self.dets(x, tf, tm)):
                    gtb = g["gtb"]
                    biou = LP.box_iou(bx, gtb)[0] if len(gtb) else torch.zeros(len(bx), 0, device="cuda")
                    if full:
                        counts[n]["0.3"].append(int((sc >= 0.3).sum())); counts[n]["0.5"].append(int((sc >= 0.5).sum()))
                        cb = g["crowd"]
                        if len(cb):
                            lt, rb = torch.max(bx[:, None, :2], cb[None, :, :2]), torch.min(bx[:, None, 2:4], cb[None, :, 2:])
                            ioa = (rb - lt).clamp(min=0).prod(-1) / ((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])).clamp(min=1e-6)[:, None]
                            in_crowd = (ioa.max(1).values >= 0.5).cpu().numpy()
                        else:
                            in_crowd = np.zeros(len(bx), bool)
                        stats[n].append(dict(score=sc.cpu().numpy(), biou=biou.cpu().numpy(), miou=biou.cpu().numpy(), in_crowd=in_crowd, cats=g["cats"], area=g["area"]))
                    else:
                        best = biou.max(0).values if len(gtb) else torch.zeros(0, device="cuda")
                        stats[n].append(dict(hit=(best >= 0.5).cpu().numpy(), cats=g["cats"]))
            if ii % 100 == 0:
                print(f"  {ii}/{len(self.gts)} {time.time() - t0:.0f}s", flush=True)
        res = {}
        for n in names:
            if full:
                r = LP.summarize(stats[n], counts[n])
                res[n] = dict(recall={k: r["box_ar100"][k] for k in ("all", "seen_voc", "unseen_nonvoc")}, ap50={k: r["box_ap50"][k] for k in ("all", "seen_voc", "unseen_nonvoc")},
                              recall_at_0_3=r["box_recall_at_0_3"]["all"], dets_at_0_3=r["dets_per_img_at_0_3"])
            else:
                tot = {"all": [0, 0], "seen_voc": [0, 0], "unseen_nonvoc": [0, 0]}
                for s in stats[n]:
                    for h, c in zip(s["hit"], s["cats"]):
                        for grp in ("all", "seen_voc" if c in VOC else "unseen_nonvoc"):
                            tot[grp][0] += int(h); tot[grp][1] += 1
                res[n] = dict(recall={k: round(v[0] / max(v[1], 1), 3) for k, v in tot.items()})
        return res


def val_gts():
    ann = json.load(open(f"{LP.COCO}/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = sorted(ann["images"], key=lambda i: i["id"])[:500]
    by = defaultdict(list)
    for x in ann["annotations"]:
        by[x["image_id"]].append(x)
    xy = lambda x, im: [x["bbox"][0] * S / im["width"], x["bbox"][1] * S / im["height"], (x["bbox"][0] + x["bbox"][2]) * S / im["width"], (x["bbox"][1] + x["bbox"][3]) * S / im["height"]]
    out = []
    for im in imgs:
        gts = [x for x in by[im["id"]] if not x["iscrowd"] and x["area"] > 0]
        crowd = [x for x in by[im["id"]] if x["iscrowd"]]
        out.append(dict(gtb=torch.tensor([xy(x, im) for x in gts], device="cuda").reshape(-1, 4), crowd=torch.tensor([xy(x, im) for x in crowd], device="cuda").reshape(-1, 4),
                        cats=[names[x["category_id"]] for x in gts], area=[x["area"] / (im["width"] * im["height"]) for x in gts]))
    return out


def dev_data(n=300):
    rows = json.load(open(os.path.join(LP.OUT, "gt_train.json")))
    files = sorted(glob.glob(os.path.join(LP.OUT, "feat_420_*.npy")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    feats = [np.load(p, mmap_mode="r") for p in files]
    total = sum(len(f) for f in feats)
    flat = np.concatenate([np.asarray(f[:]) for f in feats[-1:]])
    k0 = total - n
    base = total - len(feats[-1])
    dev_feats = flat[k0 - base:]
    gts = []
    for r in rows[k0:total]:
        gts.append(dict(gtb=torch.tensor(r["boxes"], device="cuda").reshape(-1, 4).clamp(0, 1) * S, cats=r["cats"]))
    return dev_feats, gts


def pad(v, n=32):
    f = torch.zeros(n, v.shape[-1], dtype=torch.float32)
    f[:len(v)] = v
    m = torch.zeros(n, dtype=torch.bool)
    m[:len(v)] = True
    return f, m


def build(emb, names_all, voc_names, freq):
    idx = {t: i for i, t in enumerate(emb["texts"])}
    Fa, Ma = emb["feats"].float(), emb["masks"]
    get = lambda ts: (Fa[[idx[t] for t in ts]], Ma[[idx[t] for t in ts]])
    obj_f, obj_m = Fa[idx["object"]], Ma[idx["object"]]
    stuff_f, stuff_m = get(V.STUFF)
    lists = {"c80": names_all, "voc20": list(voc_names), "obj": [t for t in dict.fromkeys(V.OBJECTS)]}
    lists["obj"] = [t for t in lists["obj"] if t in idx]
    P = {}

    def meanpad(Fx, Mx):
        return Fx.mean(0), Mx.any(0)

    def meanvalid(Fx, Mx):
        c = Mx.sum(0).clamp(min=1)[:, None]
        return (Fx * Mx[..., None]).sum(0) / c, Mx.any(0)

    def meannorm(Fx, Mx):
        c = Mx.sum(0).clamp(min=1)[:, None]
        scale = Fx[Mx].norm(dim=-1).mean()
        Fn = F.normalize(Fx, dim=-1) * Mx[..., None]
        v = Fn.sum(0) / c
        return v * (scale / v[Mx.any(0)].norm(dim=-1).mean()), Mx.any(0)

    def pooled(Fx, Mx, k):
        v = Fx[Mx].mean(0)
        f, m = pad(v[None].expand(k, -1))
        return f, m

    def concat(Fx, Mx, sel, per):
        toks = []
        for i in sel:
            v = Fx[i][Mx[i]]
            toks.append(v[:per] if per else v[1:-1])
        return pad(torch.cat(toks)[:32])

    g = torch.Generator().manual_seed(0)
    cons = {}
    for ln, ts in lists.items():
        Fx, Mx = get(ts)
        mv, mm = meanvalid(Fx, Mx)
        cons[f"{ln}/mean_pad"] = meanpad(Fx, Mx)
        cons[f"{ln}/mean_valid"] = (mv, mm)
        cons[f"{ln}/mean_l2"] = meannorm(Fx, Mx)
        for k in (1, 3, 8):
            cons[f"{ln}/pooled_x{k}"] = pooled(Fx, Mx, k)
        for per, cnt in ((4, 8), (2, 16), (0, 32)):
            if len(ts) >= cnt:
                for sd in range(3):
                    sel = torch.randperm(len(ts), generator=g)[:cnt].tolist()
                    cons[f"{ln}/concat_{cnt}x{per or 'content'}_s{sd}"] = concat(Fx, Mx, sel, per)
        w = torch.tensor([freq.get(t, 0.0) for t in ts])
        if ln == "c80":
            w = w / w.sum()
            cons["c80/mean_freq"] = (((Fx * Mx[..., None]) * w[:, None, None]).sum(0) / ((Mx * w[:, None]).sum(0).clamp(min=1e-6)[:, None]), Mx.any(0))
        stf, stm = meanvalid(stuff_f, stuff_m)
        for b in (0.25, 0.5, 1.0):
            m_all = mm | stm
            cons[f"{ln}/minus_stuff_b{b}"] = ((mv - b * stf) * m_all[:, None], m_all)
        for al in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0):
            m_all = mm | obj_m
            cons[f"{ln}/obj+{al}(mean-obj)"] = ((obj_f + al * (mv - obj_f)) * m_all[:, None], m_all)
        pooled_v = torch.stack([Fx[i][Mx[i]].mean(0) for i in range(len(ts))])
        c = pooled_v - pooled_v.mean(0)
        u, s_, vt = torch.linalg.svd(c, full_matrices=False)
        d = vt[0]
        proj = c @ d
        for al in (1.0, 2.0, 4.0):
            f = obj_f.clone()
            f[obj_m] = f[obj_m] + al * proj.std() * d
            cons[f"{ln}/obj+pc1_x{al}"] = (f, obj_m)
        f = obj_f.clone()
        f[obj_m] = f[obj_m] + (pooled_v.mean(0) - obj_f[obj_m].mean(0))
        cons[f"{ln}/obj+meanshift"] = (f, obj_m)
    return cons, lists


def cmd_eval(a):
    names, ann = coco_names()
    emb = torch.load(os.path.join(OUT, "emb.pt"))
    freq = defaultdict(float)
    for r in json.load(open(os.path.join(LP.OUT, "gt_train.json"))):
        for c in r["cats"]:
            freq[c] += 1.0
    cons, lists = build(emb, names, VOC, freq)
    idx = {t: i for i, t in enumerate(emb["texts"])}
    base = {}
    for t in ("object", "thing"):
        base[t] = (emb["feats"][idx[t]].float(), emb["masks"][idx[t]])
    for n in ("all_t8", "voc_t8"):
        d = torch.load(os.path.join(LP.OUT, n + ".pt"))
        base[n] = (d["text_features"][0].float(), d["text_mask"][0])
    nn_ = json.load(open(os.path.join(OUT, "nearest.json")))
    near = []
    for k in ("all_t8/token_match", "voc_t8/token_match", "all_t8/cos_mean_pooled"):
        for t, _ in nn_[k]["top20"][:3]:
            if t not in near:
                near.append(t)
    near_p = {}
    E, model, proc, wr = LP.load_model(S)
    for t in near:
        if t in idx:
            near_p["word:" + t] = (emb["feats"][idx[t]].float(), emb["masks"][idx[t]])
        else:
            f, m = encode(model, proc, [t])
            near_p["word:" + t] = (f[0].float(), m[0])
    long_txt = ". ".join(names) + "."
    f, m = encode(model, proc, [long_txt, ". ".join(VOC) + "."])
    base["long_c80"] = (f[0].float(), m[0]); base["long_voc20"] = (f[1].float(), m[1])
    del model.text_encoder, model.vision_encoder
    wr.vision_enc.layers = None
    torch.cuda.empty_cache()
    allp = {**base, **near_p, **cons}
    print(f"{len(allp)} prompts", flush=True)
    if a.picks:
        dres = json.load(open(os.path.join(OUT, "dev.json")))
    else:
        dev_feats, dev_gts = dev_data(300)
        dev = Bench(wr, dev_feats, dev_gts)
        t0 = time.time()
        dres = dev.run(allp, full=False)
        print(f"dev done {time.time() - t0:.0f}s", flush=True)
        json.dump(dres, open(os.path.join(OUT, "dev.json"), "w"), indent=1)
    rk = sorted(cons, key=lambda n: -dres[n]["recall"]["all"])
    best_all = [n for n in rk if not n.startswith("voc20")][:3]
    best_voc = [n for n in rk if n.startswith("voc20")][:3]
    best_c80 = [n for n in rk if n.startswith("c80")][:2]
    print("best:", best_all, best_voc, best_c80, flush=True)
    for n in rk[:12]:
        print(n, dres[n]["recall"], flush=True)
    chosen = list(dict.fromkeys(list(base) + list(near_p) + best_all + best_voc + best_c80))
    if a.picks:
        chosen = list(dict.fromkeys(list(base) + a.picks))
    val = Bench(wr, np.load(os.path.join(OUT, "feat_val_420.npy"), mmap_mode="r"), val_gts())
    vres = val.run({n: allp[n] for n in chosen}, full=True)
    json.dump(dict(eval=vres, dev=dres, chosen=chosen), open(os.path.join(OUT, "eval_picks.json" if a.picks else "eval.json"), "w"), indent=1)
    for n in chosen:
        r = vres[n]
        print(f"{n:45s} R {r['recall']['all']:.3f} / {r['recall']['seen_voc']:.3f} / {r['recall']['unseen_nonvoc']:.3f}  AP {r['ap50']['all']:.3f} / {r['ap50']['seen_voc']:.3f} / {r['ap50']['unseen_nonvoc']:.3f}  dev {dres[n]['recall']['all']:.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prep")
    e = sub.add_parser("eval")
    e.add_argument("--picks", nargs="*", default=[])
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"prep": cmd_prep, "eval": cmd_eval}[a.cmd](a)


if __name__ == "__main__":
    main()
