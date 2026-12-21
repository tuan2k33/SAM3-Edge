#!/usr/bin/env python3
"""One class slot, N labels (research/NOTES.md section 4): the learned class-agnostic prompt runs as a single slot, then every decoder query is labelled
by SAM3's own dot-product scoring against the N class text features, so the head costs one slot for any N. Compared per class on COCO val2017 (first
--n images, imgsz 420, fix = true, FP16) with the normal one-slot-per-class run:

  a        80 slots, one per class name (5 per pass); score = sigmoid(logit) * sigmoid(presence) of the slot
  b_*      1 slot (--prompt, default all_t8); query q has objectness o_q (the slot's own score) and class logits l_qk = scoring(q, text_k):
             b_cls   sigmoid(l_qk)          b_soft  o_q * softmax_k(l_qk)          b_sig   o_q * sigmoid(l_qk)
  c_*      the same with the word "object" as the slot
  d_*      --d: all N class names in ONE slot: the valid tokens of every class are concatenated along the token axis (one text sequence, mask all
           ones), fused once, and class c is scored by its own span (mean-pooled span through the scoring module, sigmoid per class, no softmax):
             d1  normal cross-attention (one softmax over all text tokens)
             d2  every text cross-attention (DETR encoder and decoder) softmaxes inside each class span and SUMS the span outputs
             d3  the same, AVERAGING the span outputs
           each with and without the single presence score multiplied in (suffix _p)

Detections: top --pairs (query, class) pairs per image, NMS per class at 0.7, top 100, then pycocotools per-class AP. Also the class accuracy of
the best query of each ground-truth box, and the timing of the head.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock .venv/bin/python research/prompt_free/classify_queries.py --n 500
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
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import learn_prompt as L

OUT = L.OUT
SHOW = ("person", "car", "truck", "bus", "dog", "cat")


def class_proj(scoring, tf, tm):
    x = scoring.text_mlp(tf) + tf
    x = scoring.text_mlp_out_norm(x)
    pooled = scoring._pool_text_features(x, tm)
    return scoring.text_proj(pooled)


def decode_slot(wr, fpn, tf, tm):
    fpn2, fpn_pos, _, _ = fpn
    boxes, logits, dq, _, presence = wr.decoder(fpn2, fpn_pos, tf, tm)
    return boxes.float().clamp(0, 1), logits.float().reshape(tf.shape[0], -1), dq.reshape(tf.shape[0], -1, dq.shape[-1]), presence.float().reshape(tf.shape[0], -1)


BLOCK = dict(mode=None, idx=None, valid=None)


def block_forward(att, orig):
    def forward(query, key, value, attention_mask=None, **kw):
        if BLOCK["mode"] is None:
            return orig(query, key, value, attention_mask=attention_mask, **kw)
        B, Q, _ = query.shape
        h, hd = att.num_attention_heads, att.head_dim
        q = att.q_proj(query).view(B, Q, h, hd).transpose(1, 2)
        k = att.k_proj(key).view(B, key.shape[1], h, hd).transpose(1, 2)[:, :, BLOCK["idx"]]
        v = att.v_proj(value).view(B, key.shape[1], h, hd).transpose(1, 2)[:, :, BLOCK["idx"]]
        s = torch.einsum("bhqd,bhckd->bhqck", q, k) * att.scaling
        s = s.masked_fill(~BLOCK["valid"][None, None, None], float("-inf")).softmax(-1)
        o = torch.einsum("bhqck,bhckd->bhqcd", s, v)
        o = o.sum(3) if BLOCK["mode"] == "sum" else o.mean(3)
        return att.o_proj(o.transpose(1, 2).reshape(B, Q, h * hd)), None
    return forward


def install_block(wr):
    d = wr.decoder
    mods = [l.cross_attn for l in d.detr_encoder.layers] + [l.text_cross_attn for l in d.detr_decoder.layers]
    for m in mods:
        m.forward = block_forward(m, m.forward)
    return len(mods)


def spans_of(feats, masks):
    lens = masks.sum(1).tolist()
    tf = torch.cat([f[:n] for f, n in zip(feats, lens)])[None]
    starts = np.cumsum([0] + lens)
    kmax = max(lens)
    idx = torch.zeros(len(lens), kmax, dtype=torch.long)
    valid = torch.zeros(len(lens), kmax, dtype=torch.bool)
    for c, n in enumerate(lens):
        idx[c, :n] = torch.arange(starts[c], starts[c] + n)
        valid[c, :n] = True
    return tf, torch.ones(1, tf.shape[1], dtype=torch.bool, device=tf.device), idx.cuda(), valid.cuda(), lens


def labelled(boxes, scores, pairs, S, W, H, image_id, cat_ids, nms_thr):
    flat = scores.flatten()
    top = flat.topk(min(pairs, flat.numel())).indices
    qi, ki = top // scores.shape[1], top % scores.shape[1]
    b, s = boxes[qi], flat[top]
    keep = torchvision.ops.batched_nms(b, s, ki, nms_thr)[:100]
    b, s, k = (b[keep] * torch.tensor([W, H, W, H], device=b.device)).cpu().numpy(), s[keep].cpu().numpy(), ki[keep].cpu().numpy()
    return [dict(image_id=image_id, category_id=cat_ids[c], bbox=[round(float(x[0]), 2), round(float(x[1]), 2), round(float(x[2] - x[0]), 2),
                                                                 round(float(x[3] - x[1]), 2)], score=round(float(v), 5)) for x, v, c in zip(b, s, k)]


def coco_eval(gt, dets, ids, cat_ids, names):
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return {}
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.params.imgIds = ids
    ev.evaluate(); ev.accumulate()
    pr = ev.eval["precision"]
    ap = lambda p: float(p[p > -1].mean()) if (p > -1).any() else 0.0
    per = {n: dict(ap=round(ap(pr[:, :, k, 0, 2]), 3), ap50=round(ap(pr[0, :, k, 0, 2]), 3)) for k, n in enumerate(names)}
    return dict(ap=round(float(np.mean([v["ap"] for v in per.values()])), 4), ap50=round(float(np.mean([v["ap50"] for v in per.values()])), 4), per=per)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--imgsz", type=int, default=420)
    ap.add_argument("--prompt", default=os.path.join(OUT, "all_t8.pt"))
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--nms", type=float, default=0.7)
    ap.add_argument("--skip-a", action="store_true")
    ap.add_argument("--d", action="store_true")
    ap.add_argument("--subset", type=int, default=0)
    a = ap.parse_args()
    from pycocotools.coco import COCO as CocoGT
    S = a.imgsz
    gt = CocoGT(f"{L.COCO}/instances_val2017.json")
    cats = sorted(gt.dataset["categories"], key=lambda c: c["id"])
    cats = cats[:a.subset] if a.subset else cats
    names, cat_ids = [c["name"] for c in cats], [c["id"] for c in cats]
    ids = sorted(gt.getImgIds())[:a.n]
    E, model, proc, wr = L.load_model(S)
    feats, masks = E.encode_concepts(model, proc, names)
    obj_f, obj_m = E.encode_concepts(model, proc, ["object"])
    del model.text_encoder
    torch.cuda.empty_cache()
    scoring = wr.decoder.dot_product_scoring
    with torch.no_grad():
        cls_tf, cls_tm = feats.half(), masks.bool()
        proj = class_proj(scoring, cls_tf, cls_tm)
    d = torch.load(a.prompt)
    slots = {"b": (d["text_features"][:1].half().cuda(), d["text_mask"][:1].cuda()), "c": (obj_f.half(), obj_m.bool())}
    passes = [(feats[i:i + 5].half(), masks[i:i + 5].bool()) for i in range(0, len(names), 5)]
    if a.d:
        a.skip_a = True
        slots = {}
        dtf, dtm, BLOCK["idx"], BLOCK["valid"], lens = spans_of(feats.half(), masks.bool())
        print(f"{install_block(wr)} text cross-attentions patched; {len(lens)} spans, tokens per class min {min(lens)} max {max(lens)}, total {sum(lens)}", flush=True)
    z = zipfile.ZipFile(f"{L.COCO}/val2017.zip")
    tm_d = defaultdict(float)
    dets = defaultdict(list)
    conf = {"b": [0, 0, 0], "c": [0, 0, 0]}
    tm_a = tm_b = 0.0
    t0 = time.time()
    for ii, i in enumerate(ids):
        im = gt.imgs[i]
        W, H = im["width"], im["height"]
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        with torch.no_grad():
            fpn = wr.vision_enc(L.pixels(img, S).half())
            if not a.skip_a:
                torch.cuda.synchronize(); t = time.time()
                B, Sc = [], []
                for tf, tm in passes:
                    wr.K = tf.shape[0]
                    bx, lg, _, pr = decode_slot(wr, tuple(x.expand(tf.shape[0], *x.shape[1:]) for x in fpn), tf, tm)
                    B.append(bx); Sc.append(lg.sigmoid() * pr.sigmoid())
                torch.cuda.synchronize(); tm_a += time.time() - t
                bx, sc = torch.cat(B), torch.cat(Sc)
                flat_b = bx.flatten(0, 1)
                flat_s = sc.flatten()
                kk = torch.arange(len(names), device="cuda").repeat_interleave(bx.shape[1])
                top = flat_s.topk(a.pairs).indices
                keep = torchvision.ops.batched_nms(flat_b[top], flat_s[top], kk[top], a.nms)[:100]
                for j in keep.tolist():
                    p = top[j]
                    x = (flat_b[p] * torch.tensor([W, H, W, H], device="cuda")).cpu().numpy()
                    dets["a"].append(dict(image_id=i, category_id=cat_ids[int(kk[p])], bbox=[round(float(x[0]), 2), round(float(x[1]), 2),
                                                                                          round(float(x[2] - x[0]), 2), round(float(x[3] - x[1]), 2)],
                                          score=round(float(flat_s[p]), 5)))
            for tag, (tf, tm) in slots.items():
                wr.K = 1
                torch.cuda.synchronize(); t = time.time()
                bx, lg, dq, pr = decode_slot(wr, fpn, tf, tm)
                logit = (scoring.query_proj(dq.half()) @ proj.T).float() * scoring.scale
                logit = logit.clamp(-scoring.clamp_max_val, scoring.clamp_max_val)[0]
                torch.cuda.synchronize()
                if tag == "b":
                    tm_b += time.time() - t
                obj = (lg.sigmoid() * pr.sigmoid())[0]
                for name, sc in (("cls", logit.sigmoid()), ("soft", obj[:, None] * logit.softmax(-1)), ("sig", obj[:, None] * logit.sigmoid())):
                    dets[f"{tag}_{name}"] += labelled(bx[0], sc, a.pairs, S, W, H, i, cat_ids, a.nms)
                anns = [x for x in gt.imgToAnns[i] if not x["iscrowd"] and x["area"] > 0]
                if anns:
                    g = torch.tensor([[x["bbox"][0], x["bbox"][1], x["bbox"][0] + x["bbox"][2], x["bbox"][1] + x["bbox"][3]] for x in anns], device="cuda")
                    iou = L.box_iou(bx[0] * torch.tensor([W, H, W, H], device="cuda"), g)[0]
                    best = iou.argmax(0)
                    ok = iou.max(0).values >= 0.5
                    order = logit.argsort(-1, descending=True)
                    for j, x in enumerate(anns):
                        if ok[j]:
                            r = order[best[j]].tolist().index(cat_ids.index(x["category_id"]))
                            conf[tag][0] += 1; conf[tag][1] += r == 0; conf[tag][2] += r < 5
            if a.d:
                for mode, tag in ((None, "d1"), ("sum", "d2"), ("mean", "d3")):
                    BLOCK["mode"] = mode
                    wr.K = 1
                    torch.cuda.synchronize(); t = time.time()
                    bx, lg, dq, pr = decode_slot(wr, fpn, dtf, dtm)
                    logit = (scoring.query_proj(dq.half()) @ proj.T).float() * scoring.scale
                    logit = logit.clamp(-scoring.clamp_max_val, scoring.clamp_max_val)[0]
                    torch.cuda.synchronize(); tm_d[tag] += time.time() - t
                    dets[tag] += labelled(bx[0], logit.sigmoid(), a.pairs, S, W, H, i, cat_ids, a.nms)
                    dets[tag + "_p"] += labelled(bx[0], logit.sigmoid() * pr.sigmoid()[0], a.pairs, S, W, H, i, cat_ids, a.nms)
                BLOCK["mode"] = None
        if ii % 50 == 0:
            print(f"{ii}/{len(ids)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for k, v in dets.items():
        res[k] = coco_eval(gt, v, ids, cat_ids, names)
        json.dump(v, open(os.path.join(OUT, f"cq_dets_{k}_{S}_n{a.n}{'_c' + str(a.subset) if a.subset else ''}.json"), "w"))
        print(f"{k}: mAP {res[k]['ap']} AP50 {res[k]['ap50']} " + " ".join(f"{n} {res[k]['per'][n]['ap']}/{res[k]['per'][n]['ap50']}" for n in SHOW), flush=True)
    res["class_acc"] = {t: dict(matched=c[0], top1=round(c[1] / max(c[0], 1), 3), top5=round(c[2] / max(c[0], 1), 3)) for t, c in conf.items()}
    res["timing_ms_per_image"] = dict(a_80_slots=round(1000 * tm_a / len(ids), 1), b_1_slot_plus_matmul=round(1000 * tm_b / len(ids), 1),
                                      **{k: round(1000 * v / len(ids), 1) for k, v in tm_d.items()})
    print(res["class_acc"], res["timing_ms_per_image"])
    path = os.path.join(OUT, f"cq_eval_{'d_' if a.d else ''}{S}_n{a.n}{'_c' + str(a.subset) if a.subset else ''}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(path)


if __name__ == "__main__":
    main()
