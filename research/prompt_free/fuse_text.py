#!/usr/bin/env python3
"""N classes with fewer than N text slots and no training (research/NOTES.md section 4, "One slot + query classification"). Same images, subsets and
evaluation as few_class.py (val2017 images containing a subset class, first --n, imgsz 420, fix = true, FP16, per-class pycocotools AP on the subset,
top 100, NMS 0.7 per class). Baseline a = one slot per class.

Fused text (one slot, built from the N encoded class texts, no new weights):
  tokmean / toksum / tokmax   token-wise mean / sum / max over the classes (positions aligned from BOS, mask = union)
  poolmean                    one token: the mean of the per-class mean-pooled text features
  poolnorm                    one token: the same after scaling every class vector to the mean norm
  grp<m>                      m slots, each the tokmean of a cluster of classes (agglomerative, cosine of the projected class vectors)
  hand4                       N = 8 only: 4 hand groups person / car bus bicycle / dog cat / cup chair, tokmean each
Labels of a fused slot (per query q, own logit o_q, class logits l_qc = scoring(q, text_c) of SAM3's dot-product scoring):
  sig  sigmoid(l)      osoft  sigmoid(o) * softmax_c(l)      oarg  sigmoid(o) on argmax_c(l) only
  with the class logits raw, or calibrated: _cal minus the class mean over all queries and images, _z z-scored the same way, _img minus the
  class mean over the image's queries, _obj minus the class mean over queries with sigmoid(o) > 0.3
Class-specific compute on top of a fused slot (tokmean):
  hdec    DETR encoder once with the fused text, decoder once per class with its own text (memory shared)
  hlast<L> encoder and the first 6-L decoder layers once with the fused text, the last L decoder layers once per class
  sem     fused slot boxes, class = mean semantic-seg probability inside the box, the semantic head run per class on the fused encoder memory
          (prompt cross-attention with the class text + pixel decoder + semantic projection); score sigmoid(o) * that (sem) or on its argmax (semarg)

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock -w 7200 ~/.dev/gpu.lock timeout 5400 .venv/bin/python research/prompt_free/fuse_text.py
"""
import argparse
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn_prompt as L
import classify_queries as CQ
import few_class as FC

OUT = L.OUT
FUSE = ("tokmean", "toksum", "tokmax", "poolmean", "poolnorm")
LABELS = ("sig", "osoft", "oarg")
CALS = ("", "_cal", "_z", "_img", "_obj")


def pad(pc):
    N, kmax = len(pc), max(len(x) for x in pc)
    tf = torch.zeros(N, kmax, 256, dtype=torch.half, device="cuda")
    tm = torch.zeros(N, kmax, dtype=torch.bool, device="cuda")
    for c, x in enumerate(pc):
        tf[c, :len(x)], tm[c, :len(x)] = x, True
    return tf, tm


def fuse(pc, how):
    tf, tm = pad(pc)
    w = tm[..., None].half()
    if how in ("tokmean", "toksum"):
        s = (tf * w).sum(0)
        out = s / w.sum(0).clamp(min=1) if how == "tokmean" else s
        return out[None], tm.any(0)[None]
    if how == "tokmax":
        return tf.masked_fill(~tm[..., None], -1e4).max(0).values.masked_fill(~tm.any(0)[:, None], 0)[None], tm.any(0)[None]
    pooled = (tf * w).sum(1) / w.sum(1)
    if how == "poolnorm":
        n = pooled.float().norm(dim=-1, keepdim=True)
        pooled = (pooled.float() / n * n.mean()).half()
    return pooled.mean(0)[None, None], torch.ones(1, 1, dtype=torch.bool, device="cuda")


def clusters(proj, m):
    x = F.normalize(proj.float(), dim=-1)
    sim = (x @ x.T).cpu().numpy()
    groups = [[i] for i in range(len(x))]
    while len(groups) > m:
        best, pair = -9, None
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                s = np.mean([sim[a, b] for a in groups[i] for b in groups[j]])
                if s > best:
                    best, pair = s, (i, j)
        i, j = pair
        groups[i] += groups.pop(j)
    return [sorted(g) for g in groups]


def class_logits(scoring, dq, proj):
    lg = (scoring.query_proj(dq.half()) @ proj.T).float() * scoring.scale
    return lg.clamp(-scoring.clamp_max_val, scoring.clamp_max_val)


def encode(dd, fpn, tf, tm):
    fpn2, fpn_pos = fpn[0], fpn[1]
    return dd.detr_encoder(vision_features=[fpn2], text_features=tf, vision_pos_embeds=[fpn_pos], text_mask=tm)


def text_mask_4d(dd, hidden, tf, tm):
    from transformers.masking_utils import create_bidirectional_mask
    return create_bidirectional_mask(config=dd.detr_decoder.config, inputs_embeds=hidden, attention_mask=tm, encoder_hidden_states=tf)


def decode_split(dd, enc, ta, tb, switch):
    import fix
    dec = dd.detr_decoder
    mem, pos, shapes = enc.last_hidden_state, enc.pos_embeds_flattened, enc.spatial_shapes
    H, W = int(shapes[0, 0]), int(shapes[0, 1])
    dec.position_encoding.cells = ((fix.SIZE_GRID, fix.SIZE_GRID) if fix.SIZE_GRID else (H, W)) if fix.BOX_SIZE_FIX else None
    B = mem.shape[0]
    hidden = torch.cat([dec.presence_token.weight[None].expand(B, -1, -1), dec.query_embed.weight[None].expand(B, -1, -1)], 1)
    ref = dec.reference_points.weight[None].expand(B, -1, -1).sigmoid()
    tf, tm = ta
    tmask = text_mask_4d(dd, hidden, tf, tm)
    for li, layer in enumerate(dec.layers):
        if li == switch:
            tf, tm = tb
            n = tf.shape[0]
            hidden, ref, mem, pos = (t.expand(n, *t.shape[1:]) for t in (hidden, ref, mem, pos))
            tmask = text_mask_4d(dd, hidden, tf, tm)
        qpos = dec.ref_point_head(dec.position_encoding.encode_boxes(ref))
        vmask = F.pad(dec._get_rpb_matrix(ref, (shapes[0, 0], shapes[0, 1])), (0, 0, 1, 0), value=0)
        hidden = layer(hidden, query_pos=qpos, text_features=tf, vision_features=mem, vision_pos_encoding=pos, text_cross_attn_mask=tmask,
                       vision_cross_attn_mask=vmask)
        last_ref = ref
        q = dec.output_layer_norm(hidden[:, 1:])
        ref = (dec.box_head(q) + dd._inv_sigmoid(ref)).sigmoid()
    boxes = dd._cxcywh_to_xyxy((dd._inv_sigmoid(last_ref) + dd.box_head(q)).sigmoid()).float().clamp(0, 1)
    pres = dec.presence_head(dec.presence_layer_norm(hidden[:, :1])).squeeze(-1).clamp(-dec.clamp_presence_logit_max_val, dec.clamp_presence_logit_max_val)
    return boxes, q, pres.float()


def to_dets(boxes, scores, cids, pairs, nms, W, H, i):
    N, Q = scores.shape
    fb = boxes.reshape(-1, 4) if boxes.dim() == 3 else boxes[None].expand(N, -1, -1).reshape(-1, 4)
    fs = scores.reshape(-1)
    kk = torch.arange(N, device=fs.device).repeat_interleave(Q)
    top = fs.topk(min(pairs, fs.numel())).indices
    keep = torchvision.ops.batched_nms(fb[top], fs[top], kk[top], nms)[:100]
    p = top[keep]
    b = (fb[p] * torch.tensor([W, H, W, H], device=fb.device)).cpu().numpy()
    s, k = fs[p].cpu().numpy(), kk[p].cpu().numpy()
    return [dict(image_id=i, category_id=cids[c], bbox=[round(float(x[0]), 2), round(float(x[1]), 2), round(float(x[2] - x[0]), 2),
                                                        round(float(x[3] - x[1]), 2)], score=round(float(v), 5)) for x, v, c in zip(b, s, k)]


def label_scores(o, l, lab, member):
    lm = l.masked_fill(~member, -1e4)
    if lab == "sig":
        return l.sigmoid().masked_fill(~member, 0).T
    ob = o.sigmoid()[:, None]
    if lab == "osoft":
        return (ob * lm.softmax(-1)).T
    return (ob * F.one_hot(lm.argmax(-1), l.shape[1]).float()).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--imgsz", type=int, default=420)
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--nms", type=float, default=0.7)
    ap.add_argument("--subsets", type=int, nargs="+", default=[2, 4, 8])
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--eval", help="evaluate a saved ft_raw_*.pt (no GPU) instead of running the model")
    ap.add_argument("--eval-n", type=int, nargs="+", help="with --eval: only these subsets (one process per subset keeps the RAM under 7 GB)")
    a = ap.parse_args()
    from pycocotools.coco import COCO as CocoGT
    S = a.imgsz
    gt = CocoGT(f"{L.COCO}/instances_val2017.json")
    if a.eval:
        return evaluate(a, gt, torch.load(a.eval, weights_only=False))
    name2id = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    E, model, proc, wr = L.load_model(S)
    feats, masks = E.encode_concepts(model, proc, FC.ALL)
    per_class = [feats[i, :int(masks[i].sum())].half() for i in range(len(FC.ALL))]
    del model.text_encoder
    torch.cuda.empty_cache()
    dd = wr.decoder
    scoring = dd.dot_product_scoring
    sem_proj = model.mask_decoder.semantic_projection
    plan, info = {}, {}
    for N in a.subsets:
        pc = per_class[:N]
        tfa, tma = pad(pc)
        with torch.no_grad():
            proj = CQ.class_proj(scoring, tfa, tma)
            slots = {f: [(fuse(pc, f), list(range(N)))] for f in FUSE}
            for m in (2, 4):
                if m < N:
                    g = clusters(proj, m)
                    slots[f"grp{m}"] = [(fuse([pc[c] for c in gi], "tokmean"), gi) for gi in g]
                    info[f"{N}_grp{m}"] = [[FC.ALL[c] for c in gi] for gi in g]
                    print(N, f"grp{m}", info[f"{N}_grp{m}"], flush=True)
            if N == 8:
                g = [[0], [1, 5, 6], [2, 7], [3, 4]]
                slots["hand4"] = [(fuse([pc[c] for c in gi], "tokmean"), gi) for gi in g]
                info["8_hand4"] = [[FC.ALL[c] for c in gi] for gi in g]
        plan[N] = dict(tfa=tfa, tma=tma, proj=proj, slots=slots, fused=fuse(pc, "tokmean"))
    cat_of = {N: [name2id[n] for n in FC.SUBSETS[N]] for N in a.subsets}
    imgs = {N: sorted(set().union(*[set(gt.getImgIds(catIds=[c])) for c in cat_of[N]]))[:a.n] for N in a.subsets}
    union = sorted(set().union(*[set(v) for v in imgs.values()]))
    if a.check:
        union = union[:3]
    print({N: len(v) for N, v in imgs.items()}, "union", len(union), flush=True)
    z = zipfile.ZipFile(f"{L.COCO}/val2017.zip")
    dets = defaultdict(list)
    raw = defaultdict(list)
    tm_ = defaultdict(float)
    cnt = defaultdict(int)
    sync = torch.cuda.synchronize
    t0 = time.time()
    for ii, i in enumerate(union):
        im = gt.imgs[i]
        W, H = im["width"], im["height"]
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        with torch.no_grad():
            fpn = wr.vision_enc(L.pixels(img, S).half())
            for N in a.subsets:
                if i not in imgs[N]:
                    continue
                cnt[N] += 1
                P = plan[N]
                cids = cat_of[N]
                rep = tuple(x.expand(N, *x.shape[1:]) for x in fpn)
                sync(); t = time.time()
                bx, lg, dq, pr = CQ.decode_slot(wr, rep, P["tfa"], P["tma"])
                sync(); tm_[f"a_{N}"] += time.time() - t
                dets[f"{N}_a"] += to_dets(bx, lg.sigmoid() * pr.sigmoid(), cids, a.pairs, a.nms, W, H, i)
                if a.check and ii == 0:
                    enc = encode(dd, rep, P["tfa"], P["tma"])
                    b2, q2, p2 = decode_split(dd, enc, (P["tfa"], P["tma"]), (P["tfa"], P["tma"]), 99)
                    l2 = torch.stack([class_logits(scoring, q2[c], P["proj"][c:c + 1])[:, 0] for c in range(N)])
                    print("check custom decoder vs stock: box", float((b2 - bx).abs().max()), "logit", float((l2 - lg).abs().max()),
                          "presence", float((p2 - pr).abs().max()), flush=True)
                for name, sl in P["slots"].items():
                    sync(); t = time.time()
                    m = len(sl)
                    tf, tmk = sl[0][0] if m == 1 else pad([x[0][0][0][x[0][1][0]] for x in sl])
                    b, l1, q, p = CQ.decode_slot(wr, tuple(x.expand(m, *x.shape[1:]) for x in fpn), tf, tmk)
                    cl = class_logits(scoring, q, P["proj"])
                    outs = [(b[g], l1[g], cl[g], p[g], sl[g][1]) for g in range(m)]
                    sync(); tm_[f"{name}_{N}"] += time.time() - t
                    for g, (b, o, cl, p, members) in enumerate(outs):
                        mem = torch.zeros(N, dtype=torch.bool, device="cuda")
                        mem[members] = True
                        raw[f"{N}_{name}"].append((i, W, H, g, b.half().cpu(), o.cpu(), cl.cpu(), mem.cpu()))
                tf, tmk = P["fused"]
                sync(); t = time.time()
                enc = encode(dd, fpn, tf, tmk)
                b, q, p = decode_split(dd, enc, (tf, tmk), (P["tfa"], P["tma"]), 0)
                l2 = torch.stack([class_logits(scoring, q[c], P["proj"][c:c + 1])[:, 0] for c in range(N)])
                sync(); tm_[f"hdec_{N}"] += time.time() - t
                dets[f"{N}_hdec"] += to_dets(b, l2.sigmoid() * p.sigmoid(), cids, a.pairs, a.nms, W, H, i)
                dets[f"{N}_hdec_np"] += to_dets(b, l2.sigmoid(), cids, a.pairs, a.nms, W, H, i)
                for Lk in (1, 2, 3):
                    sync(); t = time.time()
                    enc = encode(dd, fpn, tf, tmk)
                    b, q, p = decode_split(dd, enc, (tf, tmk), (P["tfa"], P["tma"]), 6 - Lk)
                    l2 = torch.stack([class_logits(scoring, q[c], P["proj"][c:c + 1])[:, 0] for c in range(N)])
                    sync(); tm_[f"hlast{Lk}_{N}"] += time.time() - t
                    dets[f"{N}_hlast{Lk}"] += to_dets(b, l2.sigmoid() * p.sigmoid(), cids, a.pairs, a.nms, W, H, i)
                    dets[f"{N}_hlast{Lk}_np"] += to_dets(b, l2.sigmoid(), cids, a.pairs, a.nms, W, H, i)
                sync(); t = time.time()
                b, o, q, p = CQ.decode_slot(wr, fpn, tf, tmk)
                enc = encode(dd, fpn, tf, tmk)
                eh = wr._prompt_cross_attn(enc.last_hidden_state.expand(N, -1, -1), P["tfa"], P["tma"])
                fpn0, fpn1 = fpn[2], fpn[3]
                hp = wr.Hp
                ev = eh[:, :hp * hp].transpose(1, 2).reshape(N, -1, hp, hp)
                sem = sem_proj(wr.pixel_decoder([fpn0.expand(N, -1, -1, -1), fpn1.expand(N, -1, -1, -1), ev]))[:, 0].float().sigmoid()
                R = sem.shape[-1]
                g = (torch.arange(R, device="cuda").float() + 0.5) / R
                bb = b[0]
                inx = (g[None] >= bb[:, 0:1]) & (g[None] <= bb[:, 2:3])
                iny = (g[None] >= bb[:, 1:2]) & (g[None] <= bb[:, 3:4])
                box = (iny[:, :, None] & inx[:, None, :]).float()
                area = box.sum((1, 2)).clamp(min=1)
                cs = torch.einsum("qhw,chw->qc", box, sem) / area[:, None]
                sync(); tm_[f"sem_{N}"] += time.time() - t
                ob = o[0].sigmoid()[:, None]
                dets[f"{N}_sem"] += to_dets(bb, (ob * cs).T, cids, a.pairs, a.nms, W, H, i)
                dets[f"{N}_semarg"] += to_dets(bb, (ob * F.one_hot(cs.argmax(-1), N).float()).T, cids, a.pairs, a.nms, W, H, i)
                dets[f"{N}_semnorm"] += to_dets(bb, (ob * cs / cs.sum(-1, keepdim=True).clamp(min=1e-6)).T, cids, a.pairs, a.nms, W, H, i)
        if ii % 50 == 0:
            print(f"{ii}/{len(union)} {time.time() - t0:.0f}s", flush=True)
    store = dict(dets=dict(dets), raw=dict(raw), tm=dict(tm_), cnt=dict(cnt), imgs=imgs, cat_of=cat_of, info=info, union=union)
    spath = os.path.join(OUT, f"ft_raw_{S}_n{a.n}{'_check' if a.check else ''}.pt")
    torch.save(store, spath)
    print(spath, flush=True)


def evaluate(a, gt, store):
    S = a.imgsz
    dets, raw, tm_, cnt = defaultdict(list, store["dets"]), store["raw"], store["tm"], store["cnt"]
    imgs, cat_of, info, union = store["imgs"], store["cat_of"], store["info"], store["union"]
    if a.eval_n:
        raw = {k: v for k, v in raw.items() if int(k.split("_")[0]) in a.eval_n}
        dets = defaultdict(list, {k: v for k, v in dets.items() if int(k.split("_")[0]) in a.eval_n})
    for key, rows in raw.items():
        N = int(key.split("_")[0])
        cids = cat_of[N]
        allo = torch.cat([r[5] for r in rows])
        alll = torch.cat([r[6] for r in rows])
        allm = torch.cat([r[7][None].expand(len(r[5]), -1) for r in rows])
        mu = torch.stack([alll[allm[:, c], c].mean() for c in range(N)])
        sd = torch.stack([alll[allm[:, c], c].std() for c in range(N)])
        hi = allo.sigmoid() > 0.3
        muo = torch.stack([alll[allm[:, c] & hi, c].mean() if (allm[:, c] & hi).any() else mu[c] for c in range(N)])
        by_img = defaultdict(list)
        for r in rows:
            by_img[r[0]].append(r)
        for i, rs in by_img.items():
            W, H = rs[0][1], rs[0][2]
            for cal in CALS:
                for lab in LABELS:
                    bs, ss = [], []
                    for (_, _, _, g, b, o, cl, mem) in rs:
                        if cal == "_cal":
                            cl = cl - mu
                        elif cal == "_z":
                            cl = (cl - mu) / sd
                        elif cal == "_img":
                            cl = cl - cl.mean(0, keepdim=True)
                        elif cal == "_obj":
                            cl = cl - muo
                        bs.append(b.float())
                        ss.append(label_scores(o, cl, lab, mem))
                    sc = torch.cat(ss, 1)
                    bx = torch.cat(bs)
                    dets[f"{key}_{lab}{cal}"] += to_dets(bx, sc, cids, a.pairs, a.nms, W, H, i)
    res = {}
    for k in sorted(dets, key=lambda s: (int(s.split("_")[0]), s)):
        N = int(k.split("_")[0])
        res[k] = FC.coco_eval(gt, dets[k], imgs[N] if not a.check else union, cat_of[N])
        dets[k] = None
        print(k, f"mAP {res[k]['ap']} AP50 {res[k]['ap50']}", " ".join(f"{n} {x['ap']}" for n, x in res[k]["per"].items()), flush=True)
    res["timing_ms_per_image"] = {k: round(1000 * v / cnt[int(k.split("_")[-1])], 1) for k, v in tm_.items()}
    res["images"] = {str(N): len(v) for N, v in imgs.items()}
    res["groups"] = info
    print(res["timing_ms_per_image"])
    path = os.path.join(OUT, f"ft_eval_{S}_n{a.n}{'_check' if a.check else ''}{''.join(f'_{n}' for n in a.eval_n or [])}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(path)


if __name__ == "__main__":
    main()
