#!/usr/bin/env python3
"""A few classes in one slot (research/NOTES.md section 4, "One slot + query classification"). For each class subset (N = 2, 4, 8) the per-class-slot
baseline (a, N slots) is compared with one-slot variants on the val2017 images that contain a subset class (first --n), per class pycocotools AP
restricted to the subset, top 100, NMS 0.7 per class:

  d1   every name encoded alone, the spans concatenated in one slot (the 80-class d1 of classify_queries.py at small N)
  e1   one sentence "person. car. dog." (--seps: ". " and " , ") as ONE text encoder input, spans found with the tokenizer offsets
  e2   [BOS name1 EOS BOS name2 EOS ...] built by hand as one input, spans include their BOS/EOS
Each is fused once with the whole sequence and class c is scored by mean_pool(span_c) through the dot-product scoring (sigmoid per class);
suffix _blk = block-wise text cross-attention (softmax inside each span, outputs averaged); suffix _p = multiplied by the single presence score.

    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock -w 7200 ~/.dev/gpu.lock timeout 3600 .venv/bin/python research/prompt_free/few_class.py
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
import classify_queries as CQ

OUT = L.OUT
ALL = ["person", "car", "dog", "cup", "chair", "bus", "bicycle", "cat"]
SUBSETS = {2: ALL[:2], 4: ALL[:4], 8: ALL}


def find_spans(tok, text, names):
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=True)
    off = enc["offset_mapping"]
    spans, pos = [], 0
    for n in names:
        s = text.index(n, pos)
        e = s + len(n)
        pos = e
        spans.append([i for i, (a, b) in enumerate(off) if b > a and a >= s and b <= e])
    return enc["input_ids"], spans


def encode_ids(model, ids, dev):
    ids = torch.tensor([ids], device=dev)
    with torch.no_grad():
        out = model.get_text_features(input_ids=ids, attention_mask=torch.ones_like(ids))
    return out.pooler_output[0]


def pad_spans(spans, L_):
    kmax = max(len(s) for s in spans)
    idx = torch.zeros(len(spans), kmax, dtype=torch.long)
    valid = torch.zeros(len(spans), kmax, dtype=torch.bool)
    for c, s in enumerate(spans):
        idx[c, :len(s)] = torch.tensor(s)
        valid[c, :len(s)] = True
    return idx.cuda(), valid.cuda()


def class_proj_spans(scoring, seq, idx, valid):
    tf = seq[idx]
    return CQ.class_proj(scoring, tf, valid)


def coco_eval(gt, dets, ids, cat_ids):
    from pycocotools.cocoeval import COCOeval
    if not dets:
        return dict(ap=0.0, ap50=0.0, per={})
    ev = COCOeval(gt, gt.loadRes(dets), "bbox")
    ev.params.imgIds = ids
    cat_ids = sorted(cat_ids)
    ev.params.catIds = cat_ids
    ev.evaluate(); ev.accumulate()
    pr = ev.eval["precision"]
    f = lambda p: float(p[p > -1].mean()) if (p > -1).any() else 0.0
    per = {gt.cats[c]["name"]: dict(ap=round(f(pr[:, :, k, 0, 2]), 3), ap50=round(f(pr[0, :, k, 0, 2]), 3)) for k, c in enumerate(cat_ids)}
    return dict(ap=round(float(np.mean([v["ap"] for v in per.values()])), 4), ap50=round(float(np.mean([v["ap50"] for v in per.values()])), 4), per=per)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--imgsz", type=int, default=420)
    ap.add_argument("--prompt", default=os.path.join(OUT, "all_t8.pt"))
    ap.add_argument("--pairs", type=int, default=300)
    ap.add_argument("--nms", type=float, default=0.7)
    ap.add_argument("--subsets", type=int, nargs="+", default=[2, 4, 8])
    a = ap.parse_args()
    from pycocotools.coco import COCO as CocoGT
    S = a.imgsz
    gt = CocoGT(f"{L.COCO}/instances_val2017.json")
    name2id = {c["name"]: c["id"] for c in gt.dataset["categories"]}
    E, model, proc, wr = L.load_model(S)
    tok = proc.tokenizer
    dev = "cuda"
    bos, eos = tok.bos_token_id, tok.eos_token_id
    feats, masks = E.encode_concepts(model, proc, ALL)
    per_class = [feats[i, :int(masks[i].sum())].half() for i in range(len(ALL))]
    scoring = wr.decoder.dot_product_scoring
    plan = {}
    for N in a.subsets:
        names = SUBSETS[N]
        V = {}
        pc = per_class[:N]
        lens = [len(x) for x in pc]
        seq = torch.cat(pc)
        starts = np.cumsum([0] + lens)
        V["d1"] = (seq, [list(range(starts[c], starts[c + 1])) for c in range(N)])
        for tag, sep in (("e1", ". "), ("e1c", " , ")):
            text = sep.join(names) + ("." if sep == ". " else "")
            ids, spans = find_spans(tok, text, names)
            assert len(ids) <= 32, (text, len(ids))
            V[tag] = (encode_ids(model, ids, dev).half(), spans)
            print(tag, N, repr(text), len(ids), "tokens, spans", spans, flush=True)
        ids, spans = [], []
        for n in names:
            t = tok(n, add_special_tokens=False)["input_ids"]
            spans.append(list(range(len(ids), len(ids) + len(t) + 2)))
            ids += [bos] + t + [eos]
        assert len(ids) <= 32
        V["e2"] = (encode_ids(model, ids, dev).half(), spans)
        print("e2", N, len(ids), "tokens, spans", spans, flush=True)
        plan[N] = V
    del model.text_encoder
    torch.cuda.empty_cache()
    prep = {}
    for N, V in plan.items():
        prep[N] = {}
        for tag, (seq, spans) in V.items():
            idx, valid = pad_spans(spans, len(seq))
            with torch.no_grad():
                prep[N][tag] = dict(seq=seq, idx=idx, valid=valid, proj=class_proj_spans(scoring, seq, idx, valid))
    cat_of = {N: [name2id[n] for n in SUBSETS[N]] for N in a.subsets}
    imgs = {N: sorted(set().union(*[set(gt.getImgIds(catIds=[c])) for c in cat_of[N]]))[:a.n] for N in a.subsets}
    union = sorted(set().union(*[set(v) for v in imgs.values()]))
    print({N: len(v) for N, v in imgs.items()}, "union", len(union), flush=True)
    z = zipfile.ZipFile(f"{L.COCO}/val2017.zip")
    dets = defaultdict(list)
    tm = defaultdict(float)
    cnt = defaultdict(int)
    print(f"{CQ.install_block(wr)} text cross-attentions patched", flush=True)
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
                cids = cat_of[N]
                cnt[N] += 1
                CQ.BLOCK["mode"] = None
                kmax = max(len(x) for x in per_class[:N])
                tfa = torch.zeros(N, kmax, 256, dtype=torch.half, device=dev)
                tma = torch.zeros(N, kmax, dtype=torch.bool, device=dev)
                for c in range(N):
                    tfa[c, :len(per_class[c])] = per_class[c]
                    tma[c, :len(per_class[c])] = True
                wr.K = N
                torch.cuda.synchronize(); t = time.time()
                bx, lg, _, pr = CQ.decode_slot(wr, tuple(x.expand(N, *x.shape[1:]) for x in fpn), tfa, tma)
                torch.cuda.synchronize(); tm[f"a_{N}"] += time.time() - t
                for tag, sc in (("a", lg.sigmoid() * pr.sigmoid()), ("a_np", lg.sigmoid())):
                    fb, fs = bx.flatten(0, 1), sc.flatten()
                    kk = torch.arange(N, device=dev).repeat_interleave(bx.shape[1])
                    top = fs.topk(min(a.pairs, fs.numel())).indices
                    keep = torchvision.ops.batched_nms(fb[top], fs[top], kk[top], a.nms)[:100]
                    for j in keep.tolist():
                        p = top[j]
                        x = (fb[p] * torch.tensor([W, H, W, H], device=dev)).cpu().numpy()
                        dets[f"{N}_{tag}"].append(dict(image_id=i, category_id=cids[int(kk[p])], bbox=[round(float(x[0]), 2), round(float(x[1]), 2),
                                                       round(float(x[2] - x[0]), 2), round(float(x[3] - x[1]), 2)], score=round(float(fs[p]), 5)))
                for tag, d in prep[N].items():
                    CQ.BLOCK["idx"], CQ.BLOCK["valid"] = d["idx"], d["valid"]
                    seq = d["seq"][None]
                    mask = torch.ones(1, seq.shape[1], dtype=torch.bool, device=dev)
                    for mode, suf in ((None, ""), ("mean", "_blk")):
                        CQ.BLOCK["mode"] = mode
                        wr.K = 1
                        torch.cuda.synchronize(); t = time.time()
                        bx, lg, dq, pr = CQ.decode_slot(wr, fpn, seq, mask)
                        logit = (scoring.query_proj(dq.half()) @ d["proj"].T).float() * scoring.scale
                        logit = logit.clamp(-scoring.clamp_max_val, scoring.clamp_max_val)[0]
                        torch.cuda.synchronize(); tm[f"{tag}{suf}_{N}"] += time.time() - t
                        dets[f"{N}_{tag}{suf}"] += CQ.labelled(bx[0], logit.sigmoid(), a.pairs, S, W, H, i, cids, a.nms)
                        dets[f"{N}_{tag}{suf}_p"] += CQ.labelled(bx[0], logit.sigmoid() * pr.sigmoid()[0], a.pairs, S, W, H, i, cids, a.nms)
                CQ.BLOCK["mode"] = None
        if ii % 50 == 0:
            print(f"{ii}/{len(union)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for k, v in dets.items():
        N = int(k.split("_")[0])
        res[k] = coco_eval(gt, v, imgs[N], cat_of[N])
        print(k, f"mAP {res[k]['ap']} AP50 {res[k]['ap50']}", " ".join(f"{n} {x['ap']}" for n, x in res[k]["per"].items()), flush=True)
    res["timing_ms_per_image"] = {k: round(1000 * v / cnt[int(k.split("_")[-1])], 1) for k, v in tm.items()}
    res["images"] = {str(N): len(v) for N, v in imgs.items()}
    print(res["timing_ms_per_image"])
    path = os.path.join(OUT, f"fc_eval_{S}_n{a.n}.json")
    json.dump(res, open(path, "w"), indent=1)
    print(path)


if __name__ == "__main__":
    main()
