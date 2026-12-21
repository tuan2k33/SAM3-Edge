#!/usr/bin/env python3
"""Learned class-agnostic prompt for the SAM3 DETR detector (research/NOTES.md section 5): the text features of one or more class slots are trained, the
whole model frozen, so that the baked engine finds every object with no word. Steps, each its own process (GPU steps under flock):

  gt     COCO train2017 sample (boxes, category ids, crowd boxes) -> output/prompt_free_learned/gt_train.json (no GPU)
  cache  ViT + FPN level 2 features of the sample at --imgsz with fix = true, fp16 chunks -> output/prompt_free_learned/feat_<imgsz>_<i>.npy
  train  optimise the prompt on the cached features (Hungarian box + focal score loss on class-less GT, presence BCE), --cats voc|all,
         --drop a,b: category names left out of the GT (they become negatives)
         -> output/prompt_free_learned/<name>.pt = {text_features [K,32,256], text_mask [K,32], labels}
  eval   COCO val2017 (images never trained on), full FP16 model: prompts = learned .pt files, words (object) or a word list (coco80 = the 80 true
         names, 5 slots per pass); class-less box and mask recall, AR@100, AP@0.5 for seen (VOC) / unseen (non-VOC) / all categories,
         COCO-style detections json per prompt (top 100 after class-less NMS 0.7, xywh in original pixels, category_id 1); a baked
         .engine as the only prompt evaluates the engine instead
  curve  box recall and dets per image at score thresholds, from those json files (no GPU)

    .venv/bin/python research/prompt_free/learn_prompt.py gt --n 6000
    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock .venv/bin/python research/prompt_free/learn_prompt.py cache --chunk 0
    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock .venv/bin/python research/prompt_free/learn_prompt.py train --name voc_t8 --cats voc --tokens 8
    HF_TOKEN=offline HF_HUB_OFFLINE=1 flock ~/.dev/gpu.lock .venv/bin/python research/prompt_free/learn_prompt.py eval voc_t8 object coco80 --n 500
    HF_HUB_OFFLINE=1 .venv/bin/python export.py configs/baked.txt --set classes=object@output/prompt_free_learned/all_t8.pt
    flock ~/.dev/gpu.lock .venv/bin/python research/prompt_free/learn_prompt.py eval weight/sam3_420_baked_object/sam3.engine --n 500
"""
import argparse
import glob
import json
import math
import os
import random
import sys
import time
import types
import zipfile
from collections import defaultdict

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
COCO = os.environ.get("COCO_DIR", os.path.join(ROOT, "test", "data", "coco"))
OUT = os.path.join(ROOT, "output", "prompt_free_learned")
VOC = ("person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "boat", "bird", "cat", "dog", "horse", "sheep", "cow", "bottle", "chair",
       "couch", "potted plant", "dining table", "tv")
CHUNK = 500


def cmd_gt(a):
    ann = json.load(open(f"{COCO}/annotations/instances_train2017.json"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    by = defaultdict(list)
    for x in ann["annotations"]:
        by[x["image_id"]].append(x)
    imgs = [im for im in ann["images"] if any(not x["iscrowd"] for x in by[im["id"]])]
    random.Random(0).shuffle(imgs)
    rows = []
    for im in imgs[:a.n]:
        W, H = im["width"], im["height"]
        b = lambda x: [x["bbox"][0] / W, x["bbox"][1] / H, (x["bbox"][0] + x["bbox"][2]) / W, (x["bbox"][1] + x["bbox"][3]) / H]
        rows.append(dict(file=im["file_name"], id=im["id"], boxes=[b(x) for x in by[im["id"]] if not x["iscrowd"]],
                         cats=[cats[x["category_id"]] for x in by[im["id"]] if not x["iscrowd"]],
                         crowd=[b(x) for x in by[im["id"]] if x["iscrowd"]]))
    json.dump(rows, open(os.path.join(OUT, "gt_train.json"), "w"))
    print(f"{len(rows)} train images, {sum(len(r['boxes']) for r in rows)} instances, "
          f"{sum(any(c in VOC for c in r['cats']) for r in rows)} with a VOC instance")


def load_model(imgsz):
    import export as E
    from transformers.models.sam3 import Sam3Model, Sam3Processor
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    proc = Sam3Processor.from_pretrained("facebook/sam3")
    wr = E.DynamicVisionDecoderWrapper(model, "cuda", imgsz).half().cuda().eval()
    return E, model, proc, wr


def pixels(bgr, S):
    x = (cv2.cvtColor(cv2.resize(bgr, (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5
    return torch.from_numpy(x).permute(2, 0, 1)[None].cuda()


def cmd_cache(a):
    rows = json.load(open(os.path.join(OUT, "gt_train.json")))
    E, model, proc, wr = load_model(a.imgsz)
    z = zipfile.ZipFile(f"{COCO}/train2017.zip")
    for c in a.chunk:
        path = os.path.join(OUT, f"feat_{a.imgsz}_{c}.npy")
        if os.path.exists(path):
            continue
        part = rows[c * CHUNK:(c + 1) * CHUNK]
        out = None
        t0 = time.time()
        for i, r in enumerate(part):
            img = cv2.imdecode(np.frombuffer(z.read("train2017/" + r["file"]), np.uint8), cv2.IMREAD_COLOR)
            with torch.no_grad():
                f2 = wr.vision_enc(pixels(img, a.imgsz).half())[0][0]
            if out is None:
                out = np.zeros((len(part),) + tuple(f2.shape), np.float16)
            out[i] = f2.cpu().numpy()
        np.save(path + ".part.npy", out)
        os.rename(path + ".part.npy", path)
        print(f"chunk {c}: {len(part)} images in {time.time() - t0:.0f} s -> {path}", flush=True)


def box_iou(a, b):
    area = lambda x: (x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0)
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area(a)[:, None] + area(b)[None] - inter
    return inter / union.clamp(min=1e-9), union


def giou(a, b):
    iou, union = box_iou(a, b)
    lt, rb = torch.min(a[:, None, :2], b[None, :, :2]), torch.max(a[:, None, 2:], b[None, :, 2:])
    hull = (rb - lt).clamp(min=0).prod(-1)
    return iou - (hull - union) / hull.clamp(min=1e-9)


def focal(logit, target, alpha=0.25, gamma=2.0):
    p = logit.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logit, target, reduction="none")
    pt = p * target + (1 - p) * (1 - target)
    return (alpha * target + (1 - alpha) * (1 - target)) * (1 - pt) ** gamma * ce


def match(logit, boxes, gt):
    from scipy.optimize import linear_sum_assignment
    p = logit.float().sigmoid()
    cls = 0.25 * (1 - p) ** 2 * -(p + 1e-8).log() - 0.75 * p ** 2 * -(1 - p + 1e-8).log()
    cost = 2 * cls[:, None] + 5 * torch.cdist(boxes.float(), gt, p=1) - 2 * giou(boxes.float(), gt)
    q, g = linear_sum_assignment(cost.detach().cpu().numpy())
    return torch.as_tensor(q, device=gt.device), torch.as_tensor(g, device=gt.device)


def prompt_init(E, model, proc, words, tokens):
    feats, masks = E.encode_concepts(model, proc, words)
    out = []
    for f, m in zip(feats.float(), masks.bool()):
        v = f[m]
        idx = torch.arange(tokens) % len(v)
        out.append(v[idx] + 0.02 * torch.randn(tokens, v.shape[1], device=v.device) * v.std() * (torch.arange(tokens, device=v.device) >= len(v))[:, None])
    return torch.stack(out)


def to_text(P):
    K, T, D = P.shape
    feats = torch.zeros(K, E_CTX, D, device=P.device, dtype=P.dtype)
    feats[:, :T] = P
    mask = torch.zeros(K, E_CTX, dtype=torch.bool, device=P.device)
    mask[:, :T] = True
    return feats, mask


E_CTX = 32


def decode(d, fpn2, pos, tf, tm):
    enc = d.detr_encoder(vision_features=[fpn2], text_features=tf, vision_pos_embeds=[pos], text_mask=tm)
    dec = d.detr_decoder(vision_features=enc.last_hidden_state, text_features=enc.text_features, vision_pos_encoding=enc.pos_embeds_flattened,
                         text_mask=tm, spatial_shapes=enc.spatial_shapes)
    last = dec.intermediate_hidden_states[-1]
    ref = d._inv_sigmoid(dec.reference_boxes[-1].detach().float())
    boxes = d._cxcywh_to_xyxy((ref + d.box_head(last).float()).sigmoid())
    logits = d.dot_product_scoring(decoder_hidden_states=last[None], text_features=enc.text_features, text_mask=tm)[0, ..., 0]
    return boxes, logits, dec.presence_logits[-1]


def cmd_train(a):
    torch.manual_seed(a.seed)
    rows = json.load(open(os.path.join(OUT, "gt_train.json")))
    files = sorted(glob.glob(os.path.join(OUT, f"feat_{a.imgsz}_*.npy")), key=lambda p: int(p.rsplit("_", 1)[1].split(".")[0]))
    feats = [np.load(p, mmap_mode="r") for p in files]
    n = sum(len(f) for f in feats)
    locate = [(i, j) for i, f in enumerate(feats) for j in range(len(f))]
    rows = rows[:n]
    dev_n = a.dev
    drop = set(x for x in a.drop.split(",") if x)
    sel = []
    for k, r in enumerate(rows[:n - dev_n]):
        keep = [i for i, c in enumerate(r["cats"]) if (a.cats == "all" or c in VOC) and c not in drop]
        if keep:
            sel.append(k)
    sel = sel[:a.limit] if a.limit else sel
    print(f"{n} cached images, {len(sel)} used for training ({a.cats}), last {dev_n} for dev", flush=True)
    E, model, proc, wr = load_model(a.imgsz)
    P0 = prompt_init(E, model, proc, a.init.split(","), a.tokens)
    if a.slots > 1 and P0.shape[0] == 1:
        P0 = P0.repeat(a.slots, 1, 1) + 0.02 * P0.std() * torch.randn(a.slots, *P0.shape[1:], device=P0.device)
    del model.vision_encoder, model.text_encoder
    wr.vision_enc.layers = None
    torch.cuda.empty_cache()
    P = torch.nn.Parameter(P0.clone())
    K = P.shape[0]
    print(f"prompt {tuple(P.shape)}, init {a.init}, init norm per token {P0.norm(dim=-1).mean():.3f}", flush=True)
    opt = torch.optim.AdamW([P], lr=a.lr, weight_decay=0.0)
    steps = a.epochs * math.ceil(len(sel) / a.batch)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)))
    pos = wr.vision_enc.fpn_pos_2
    scale = 1024.0

    def gt_of(k):
        r = rows[k]
        keep = [i for i, c in enumerate(r["cats"]) if (a.cats == "all" or c in VOC) and c not in drop]
        return (torch.tensor([r["boxes"][i] for i in keep], device="cuda").reshape(-1, 4).clamp(0, 1),
                torch.tensor(r["crowd"], device="cuda").reshape(-1, 4))

    def forward(idx):
        x = torch.from_numpy(np.stack([feats[locate[k][0]][locate[k][1]] for k in idx])).cuda()
        B = len(idx)
        tf, tm = (P.half(), torch.ones(P.shape[:2], dtype=torch.bool, device=P.device)) if not a.pad else to_text(P.half())
        tf = tf.unsqueeze(0).expand(B, -1, -1, -1).flatten(0, 1)
        tm = tm.unsqueeze(0).expand(B, -1, -1).flatten(0, 1)
        x = x.unsqueeze(1).expand(-1, K, *x.shape[1:]).flatten(0, 1)
        boxes, logits, presence = decode(wr.decoder, x, pos.expand(B * K, -1, -1, -1), tf, tm)
        return boxes.unflatten(0, (B, K)).flatten(1, 2), logits.unflatten(0, (B, K)).flatten(1, 2), presence.reshape(B, K)

    def dev_eval():
        allrows, ngt = {"seen": [], "unseen": [], "all": []}, {"seen": 0, "unseen": 0, "all": 0}
        rec = {"seen": 0, "unseen": 0, "all": 0}
        with torch.no_grad():
            for s in range(n - dev_n, n, 8):
                idx = list(range(s, min(s + 8, n)))
                boxes, logits, presence = forward(idx)
                score = logits.float().sigmoid() * presence.float().sigmoid().repeat_interleave(200, 1)
                for b, k in enumerate(idx):
                    r = rows[k]
                    gt = torch.tensor(r["boxes"], device="cuda").reshape(-1, 4)
                    order = score[b].argsort(descending=True)[:100]
                    bx, sc = boxes[b][order].float(), score[b][order]
                    iou = box_iou(bx, gt)[0] if len(gt) else torch.zeros(len(bx), 0, device="cuda")
                    seen = torch.tensor([c in VOC for c in r["cats"]], device="cuda", dtype=torch.bool)
                    best = iou.max(0).values if len(gt) else torch.zeros(0, device="cuda")
                    for grp, m in (("seen", seen), ("unseen", ~seen), ("all", torch.ones_like(seen))):
                        ngt[grp] += int(m.sum()); rec[grp] += int((best[m] >= 0.5).sum())
        return {g: rec[g] / max(ngt[g], 1) for g in rec}

    with torch.no_grad():
        x = torch.from_numpy(np.stack([feats[locate[k][0]][locate[k][1]] for k in sel[:2]])).cuda()
        tf, tm = to_text(P.half())
        args = (x, pos.expand(2, -1, -1, -1), tf[:1].expand(2, -1, -1), tm[:1].expand(2, -1))
        b0, l0, _, _, p0 = wr.decoder(*args)
        b1, l1, p1 = decode(wr.decoder, *args)
        tf, tm = P[:1].half().expand(2, -1, -1), torch.ones(2, P.shape[1], dtype=torch.bool, device="cuda")
        b2, l2, p2 = decode(wr.decoder, x, args[1], tf, tm)
        print(f"check decode vs export decoder: box {(b0.float() - b1).abs().max():.4f} logit {(l0 - l1).abs().max():.4f} presence {(p0 - p1).abs().max():.4f}; "
              f"unpadded: box {(b0.float() - b2).abs().max():.4f} logit {(l0 - l2).abs().max():.4f}", flush=True)
    print(f"dev AR@100 before: {dev_eval()}", flush=True)
    torch.autograd.set_detect_anomaly(a.anomaly)
    step, t0 = 0, time.time()
    for ep in range(a.epochs):
        random.Random(a.seed + ep).shuffle(sel)
        tot = defaultdict(float); cnt = 0
        for s in range(0, len(sel), a.batch):
            idx = sel[s:s + a.batch]
            boxes, logits, presence = forward(idx)
            lc = lb = lg = lp = 0.0
            nb = 0
            for b, k in enumerate(idx):
                gt, crowd = gt_of(k)
                q, g = match(logits[b], boxes[b], gt)
                target = torch.zeros_like(logits[b], dtype=torch.float32)
                target[q] = 1
                weight = torch.ones_like(target)
                if len(crowd):
                    bx = boxes[b].detach().float()
                    lt, rb = torch.max(bx[:, None, :2], crowd[None, :, :2]), torch.min(bx[:, None, 2:], crowd[None, :, 2:])
                    ioa = (rb - lt).clamp(min=0).prod(-1) / ((bx[:, 2] - bx[:, 0]) * (bx[:, 3] - bx[:, 1])).clamp(min=1e-9)[:, None]
                    weight[(ioa.max(1).values > 0.5) & (target == 0)] = 0
                lc = lc + (focal(logits[b].float(), target) * weight).sum()
                mb = boxes[b][q].float()
                lb = lb + (mb - gt[g]).abs().sum()
                lg = lg + (1 - torch.diag(giou(mb, gt[g]))).sum()
                lp = lp + F.binary_cross_entropy_with_logits(presence[b].float(), torch.ones_like(presence[b].float()), reduction="sum")
                nb += len(gt)
            nb = max(nb, 1)
            loss = (a.w_cls * lc + 5 * lb + 2 * lg) / nb + lp / len(idx)
            opt.zero_grad()
            (loss * scale).backward()
            P.grad.div_(scale)
            if not torch.isfinite(P.grad).all():
                scale /= 2
                print(f"step {step}: non-finite grad, scale -> {scale}", flush=True)
                continue
            opt.step(); sched.step(); step += 1
            for kk, v in (("loss", loss), ("cls", lc / nb), ("l1", lb / nb), ("giou", lg / nb), ("pres", lp / len(idx))):
                tot[kk] += float(v.detach()) if torch.is_tensor(v) else float(v)
            cnt += 1
            if step % 100 == 0:
                print(f"ep {ep} step {step}/{steps} " + " ".join(f"{kk} {v / cnt:.3f}" for kk, v in tot.items()) + f" {time.time() - t0:.0f}s", flush=True)
                tot = defaultdict(float); cnt = 0
        print(f"ep {ep} dev AR@100: {dev_eval()}", flush=True)
    tf, tm = to_text(P.detach().float().cpu())
    labels = ["object"] if K == 1 else [f"object{k}" for k in range(K)]
    path = os.path.join(OUT, f"{a.name}.pt")
    torch.save(dict(text_features=tf, text_mask=tm, labels=labels, args=vars(a)), path)
    print(f"saved {path}", flush=True)


def polygons(a, im, S):
    m = np.zeros((S, S), np.uint8)
    seg = a["segmentation"]
    if isinstance(seg, list):
        for poly in seg:
            cv2.fillPoly(m, [(np.array(poly).reshape(-1, 2) * [S / im["width"], S / im["height"]]).round().astype(np.int32)], 1)
    return m


def nms(boxes, scores, thr):
    import torchvision
    return torchvision.ops.nms(boxes.float(), scores.float(), thr)


def engine_runner(path, S):
    import tensorrt as trt
    eng = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(open(path, "rb").read())
    ctx = eng.create_execution_context()
    ctx.set_input_shape("pixel_values", (1, 3, S, S))
    bufs = {n: torch.zeros(tuple(ctx.get_tensor_shape(n)), dtype=torch.float16, device="cuda") for n in ("detections", "masks")}
    for n, t in bufs.items():
        ctx.set_tensor_address(n, t.data_ptr())

    def run(x):
        x = x.float().contiguous()
        ctx.set_tensor_address("pixel_values", x.data_ptr())
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return bufs["detections"].clone(), bufs["masks"].clone()
    return run


class Cached(torch.nn.Module):
    def forward(self, _x):
        return self.out


def cmd_eval(a):
    ann = json.load(open(f"{COCO}/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    imgs = sorted(ann["images"], key=lambda i: i["id"])[:a.n]
    by = defaultdict(list)
    for x in ann["annotations"]:
        by[x["image_id"]].append(x)
    S = a.imgsz
    prompts = {}
    if a.prompts[0].endswith(".engine"):
        run = engine_runner(a.prompts[0], S)
        prompts[os.path.basename(os.path.dirname(a.prompts[0])) + "_trt"] = None
        venc = lambda x: x
        wr = lambda x, *_: run(x)
        cached = types.SimpleNamespace()
    else:
        E, model, proc, wr = load_model(a.imgsz)
        E.MASK_SIZE = a.mask_size
    for p in a.prompts if not prompts else ():
        if p.endswith(".pt") or os.path.exists(os.path.join(OUT, p + ".pt")):
            d = torch.load(p if p.endswith(".pt") else os.path.join(OUT, p + ".pt"))
            prompts[os.path.basename(p).removesuffix(".pt")] = [(d["text_features"].half().cuda(), d["text_mask"].cuda())]
        else:
            words = [c["name"] for c in ann["categories"]] if p == "coco80" else p.split("+")
            f, m = E.encode_concepts(model, proc, words)
            prompts[p] = [(f[i:i + 5].half(), m[i:i + 5].bool()) for i in range(0, len(words), 5)]
    if isinstance(wr, torch.nn.Module):
        del model.text_encoder
        torch.cuda.empty_cache()
        venc, cached = wr.vision_enc, Cached()
        wr.vision_enc = cached
    slots_engine = a.prompts[0].endswith(".engine")
    z = zipfile.ZipFile(f"{COCO}/val2017.zip")
    stats = {p: [] for p in prompts}
    dets_json = {p: [] for p in prompts}
    counts = {p: defaultdict(list) for p in prompts}
    t0 = time.time()
    for ii, im in enumerate(imgs):
        gts = [x for x in by[im["id"]] if not x["iscrowd"] and x["area"] > 0]
        crowd = [x for x in by[im["id"]] if x["iscrowd"]]
        img = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        with torch.no_grad():
            cached.out = venc(pixels(img, S) if slots_engine else pixels(img, S).half())
        gtb = torch.tensor([[x["bbox"][0] * S / im["width"], x["bbox"][1] * S / im["height"], (x["bbox"][0] + x["bbox"][2]) * S / im["width"],
                             (x["bbox"][1] + x["bbox"][3]) * S / im["height"]] for x in gts], device="cuda").reshape(-1, 4)
        gtm = (torch.from_numpy(np.stack([polygons(x, im, S) for x in gts])).cuda().flatten(1).float()) if gts else torch.zeros(0, S * S, device="cuda")
        crowdb = torch.tensor([[x["bbox"][0] * S / im["width"], x["bbox"][1] * S / im["height"], (x["bbox"][0] + x["bbox"][2]) * S / im["width"],
                                (x["bbox"][1] + x["bbox"][3]) * S / im["height"]] for x in crowd], device="cuda").reshape(-1, 4)
        for p, slots in prompts.items():
            D, M = [], []
            with torch.no_grad():
                if slots is None:
                    d, m = wr(cached.out)
                    D.append(d[0].float()); M.append(m[0].float())
                for tf, tm in slots or ():
                    wr.K = tf.shape[0]
                    d, m = wr(None, tf[None], tm[None])
                    D.append(d[0]); M.append(m[0])
            d, m = torch.cat(D), torch.cat(M)
            keep = nms(d[:, :4], d[:, 4], a.nms)
            keep = keep[d[keep, 4].argsort(descending=True)][:100]
            d, m = d[keep].float(), m[keep]
            counts[p]["0.3"].append(int((d[:, 4] >= 0.3).sum())); counts[p]["0.5"].append(int((d[:, 4] >= 0.5).sum()))
            pm = (F.interpolate(m[:, None].float(), size=(S, S), mode="bilinear")[:, 0] > 0.5).flatten(1).float()
            biou = box_iou(d[:, :4], gtb)[0] if len(gts) else torch.zeros(len(d), 0, device="cuda")
            inter = pm @ gtm.T
            miou = inter / (pm.sum(1, keepdim=True) + gtm.sum(1)[None] - inter + 1e-6)
            if len(crowdb):
                lt, rb = torch.max(d[:, None, :2], crowdb[None, :, :2]), torch.min(d[:, None, 2:4], crowdb[None, :, 2:])
                ioa = (rb - lt).clamp(min=0).prod(-1) / ((d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1])).clamp(min=1e-6)[:, None]
                in_crowd = (ioa.max(1).values >= 0.5).cpu().numpy()
            else:
                in_crowd = np.zeros(len(d), bool)
            stats[p].append(dict(score=d[:, 4].cpu().numpy(), biou=biou.cpu().numpy(), miou=miou.cpu().numpy(), in_crowd=in_crowd,
                                 cats=[names[x["category_id"]] for x in gts], area=[x["area"] / (im["width"] * im["height"]) for x in gts]))
            for r in d.cpu().numpy():
                x1, y1, x2, y2 = r[0] * im["width"] / S, r[1] * im["height"] / S, r[2] * im["width"] / S, r[3] * im["height"] / S
                dets_json[p].append(dict(image_id=im["id"], category_id=1, bbox=[round(float(x1), 2), round(float(y1), 2), round(float(x2 - x1), 2),
                                                                                  round(float(y2 - y1), 2)], score=round(float(r[4]), 5)))
        if ii % 50 == 0:
            print(f"{ii}/{len(imgs)} {time.time() - t0:.0f}s", flush=True)
    res = {}
    for p in prompts:
        jp = os.path.join(OUT, f"dets_{p}_{S}_n{a.n}.json")
        json.dump(dets_json[p], open(jp, "w"))
        res[p] = summarize(stats[p], counts[p])
        res[p]["dets_json"] = os.path.relpath(jp, ROOT)
        print(f"\n== {p} ({"engine" if prompts[p] is None else f"{len(prompts[p])} pass(es) of {prompts[p][0][0].shape[0]} slot(s)"}); {res[p]['dets_json']}")
        for k, v in res[p].items():
            if k != "dets_json":
                print(f"  {k}: {v}")
    out = os.path.join(OUT, f"eval_{S}_n{a.n}_{'_'.join(prompts)}.json")
    json.dump(res, open(out, "w"), indent=1)
    print(f"\n{out}")


def greedy(st, key, groups):
    rows = {g: [] for g in groups}
    ngt = {g: 0 for g in groups}
    for s in st:
        iou = s[key]
        used = set()
        gmask = {g: np.array([fn(c, ar) for c, ar in zip(s["cats"], s["area"])], bool) for g, fn in groups.items()}
        for g in groups:
            ngt[g] += int(gmask[g].sum())
        for k in np.argsort(-s["score"]):
            cand = [(iou[k, j], j) for j in range(iou.shape[1]) if j not in used]
            v, j = max(cand, default=(0.0, -1))
            if v >= 0.5:
                used.add(j)
                for g in groups:
                    if gmask[g][j]:
                        rows[g].append((s["score"][k], 1))
            elif not s["in_crowd"][k]:
                for g in groups:
                    rows[g].append((s["score"][k], 0))
    out = {}
    for g in groups:
        r = sorted(rows[g], key=lambda t: -t[0])
        tp = np.cumsum([t for _, t in r]) if r else np.zeros(0)
        nn_ = np.arange(1, len(r) + 1)
        prec, rec = tp / nn_, tp / max(ngt[g], 1)
        mono = np.maximum.accumulate(prec[::-1])[::-1] if len(r) else prec
        out[g] = round(float(np.sum(np.diff(np.concatenate([[0], rec])) * mono)), 3) if len(r) else 0.0
    return out


def summarize(st, counts):
    groups = {"all": lambda c, ar: True, "seen_voc": lambda c, ar: c in VOC, "unseen_nonvoc": lambda c, ar: c not in VOC,
              "small": lambda c, ar: ar < 0.01, "medium": lambda c, ar: 0.01 <= ar < 0.1, "large": lambda c, ar: ar >= 0.1}
    res = dict(images=len(st), instances=sum(len(s["cats"]) for s in st),
               dets_per_img_at_0_3=round(float(np.mean(counts["0.3"])), 1), dets_per_img_at_0_5=round(float(np.mean(counts["0.5"])), 1))
    for key in ("biou", "miou"):
        kind = "box" if key == "biou" else "mask"
        for thr_name, thr in (("ar100", -1), ("recall_at_0_3", 0.3)):
            line = {}
            for g, fn in groups.items():
                hit = n = 0
                for s in st:
                    m = np.array([fn(c, ar) for c, ar in zip(s["cats"], s["area"])], bool)
                    if not m.any():
                        continue
                    sel = s["score"] >= thr
                    best = s[key][sel].max(0) if sel.any() and s[key].shape[1] else np.zeros(len(m))
                    hit += int((best[m] >= 0.5).sum()); n += int(m.sum())
                line[g] = round(hit / max(n, 1), 3)
            res[f"{kind}_{thr_name}"] = line
        res[f"{kind}_ap50"] = greedy(st, key, {g: groups[g] for g in ("all", "seen_voc", "unseen_nonvoc")})
    first = st[:200]
    for key in ("biou", "miou"):
        hit = n = 0
        for s in first:
            if s[key].shape[1]:
                hit += int((s[key].max(0) >= 0.5).sum())
            n += len(s["cats"])
        res[f"{'box' if key == 'biou' else 'mask'}_ar100_first200"] = round(hit / max(n, 1), 3)
    return res


def cmd_curve(a):
    ann = json.load(open(f"{COCO}/instances_val2017.json"))
    names = {c["id"]: c["name"] for c in ann["categories"]}
    by = defaultdict(list)
    for x in ann["annotations"]:
        if not x["iscrowd"] and x["area"] > 0:
            by[x["image_id"]].append(x)
    xyxy = lambda b: [b[0], b[1], b[0] + b[2], b[1] + b[3]]
    for path in a.dets:
        dets = defaultdict(list)
        for d in json.load(open(path)):
            dets[d["image_id"]].append(d)
        ids = sorted(dets) if not a.ids else sorted(dets)[:a.ids]
        print(f"\n{os.path.basename(path)}: {len(ids)} images")
        for thr in a.thr:
            hit = defaultdict(int); n = defaultdict(int); tp = fp = 0
            for i in ids:
                ds = [d for d in dets[i] if d["score"] >= thr]
                gts = by[i]
                if gts and ds:
                    iou = box_iou(torch.tensor([xyxy(d["bbox"]) for d in ds]), torch.tensor([xyxy(g["bbox"]) for g in gts]))[0]
                    best = iou.max(0).values
                    tp_i = int((iou.max(1).values >= 0.5).sum())
                else:
                    best = torch.zeros(len(gts)); tp_i = 0
                tp += tp_i; fp += len(ds) - tp_i
                for k, g in enumerate(gts):
                    grp = "seen_voc" if names[g["category_id"]] in VOC else "unseen_nonvoc"
                    for gg in (grp, "all"):
                        n[gg] += 1; hit[gg] += int(best[k] >= 0.5)
            print(f"  score >= {thr:.2f}: {(tp + fp) / len(ids):5.1f} dets/img, box recall all {hit['all'] / n['all']:.3f} seen {hit['seen_voc'] / n['seen_voc']:.3f} "
                  f"unseen {hit['unseen_nonvoc'] / n['unseen_nonvoc']:.3f}, dets on an object {tp / max(tp + fp, 1):.2f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gt"); g.add_argument("--n", type=int, default=6000)
    c = sub.add_parser("cache"); c.add_argument("--chunk", type=int, nargs="+", default=[0]); c.add_argument("--imgsz", type=int, default=420)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True); t.add_argument("--cats", choices=("voc", "all"), default="voc"); t.add_argument("--tokens", type=int, default=8)
    t.add_argument("--slots", type=int, default=1); t.add_argument("--init", default="object"); t.add_argument("--lr", type=float, default=3e-3)
    t.add_argument("--epochs", type=int, default=3); t.add_argument("--batch", type=int, default=8); t.add_argument("--dev", type=int, default=300)
    t.add_argument("--w-cls", type=float, default=2.0); t.add_argument("--seed", type=int, default=0); t.add_argument("--imgsz", type=int, default=420)
    t.add_argument("--drop", default=""); t.add_argument("--limit", type=int, default=0); t.add_argument("--no-pad", dest="pad", action="store_false"); t.add_argument("--anomaly", action="store_true")
    e = sub.add_parser("eval")
    e.add_argument("prompts", nargs="+"); e.add_argument("--n", type=int, default=500); e.add_argument("--imgsz", type=int, default=420)
    e.add_argument("--nms", type=float, default=0.7); e.add_argument("--mask-size", type=int, default=36)
    cv = sub.add_parser("curve"); cv.add_argument("dets", nargs="+"); cv.add_argument("--thr", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3, 0.5])
    cv.add_argument("--ids", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    {"gt": cmd_gt, "cache": cmd_cache, "train": cmd_train, "eval": cmd_eval, "curve": cmd_curve}[a.cmd](a)


if __name__ == "__main__":
    main()
