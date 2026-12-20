"""Eager FP16 set-classes forward (person, car, dog, cup) on the first N COCO val2017 images that hold one of them; keeps for every detection with
score >= 0.3 after the parser's per-class NMS 0.6: the box (pixels of a 420 frame), score, class, the engine's 36 x 36 mask and the full-resolution
mask (before the 36 x 36 resize) resized to the 420 frame, as packed bits. Fresh process per run (stale ViT windows, CLAUDE.md).

    python research/mask_fix/run.py --imgsz 420 --fix 1 [--n 200] [--xattn 1]

--xattn 1 = export.py since 2026-12-20: the DETR encoder's image tokens cross-attend to the text prompt before the pixel decoder (prompt_cross_attn of
the stock Sam3MaskDecoder); --xattn 0 = export.py before, which left it out. Output <imgsz>_<fix>[_xattn].npz."""
import argparse, json, os, sys, zipfile
from collections import defaultdict

import cv2, numpy as np, torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import export as E, fix
from transformers.models.sam3 import Sam3Model, Sam3Processor

CLASSES = ["person", "car", "dog", "cup"]
REF = 420
OUT = os.path.join(ROOT, "research", "mask_fix", "runs")


def images(n, coco):
    ann = json.load(open(f"{coco}/instances_val2017.json"))
    cats = {c["id"]: c["name"] for c in ann["categories"]}
    has = defaultdict(int)
    for x in ann["annotations"]:
        if cats[x["category_id"]] in CLASSES: has[x["image_id"]] += 1
    return [im for im in sorted(ann["images"], key=lambda i: i["id"]) if has[im["id"]]][:n]


def nms(b, s, thr=0.6):
    order, keep = np.argsort(-s), []
    for i in order:
        ok = True
        for j in keep:
            xx1, yy1 = max(b[i, 0], b[j, 0]), max(b[i, 1], b[j, 1])
            xx2, yy2 = min(b[i, 2], b[j, 2]), min(b[i, 3], b[j, 3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            u = (b[i, 2] - b[i, 0]) * (b[i, 3] - b[i, 1]) + (b[j, 2] - b[j, 0]) * (b[j, 3] - b[j, 1]) - inter
            if u > 0 and inter / u > thr: ok = False; break
        if ok: keep.append(i)
    return keep


def forward(core, x):
    K = core.K
    rep = lambda t: t.unsqueeze(1).expand(-1, K, *t.shape[1:]).flatten(0, 1)
    tf, tm = core_text
    fpn2, fpn_pos, fpn0, fpn1 = core.vision_enc(x)
    boxes, logits, dq, enc_hidden, presence = core.decoder(rep(fpn2), rep(fpn_pos), tf.flatten(0, 1), tm.flatten(0, 1))
    if a.xattn:
        enc_hidden = core._prompt_cross_attn(enc_hidden, tf.flatten(0, 1), tm.flatten(0, 1))
    protos = core._prototypes(rep(fpn0), rep(fpn1), enc_hidden)
    full = torch.einsum("bqk,bkhw->bqhw", core.mask_embedder(dq), protos).sigmoid()
    m36 = F.interpolate(full, (E.MASK_SIZE, E.MASK_SIZE), mode="bilinear", align_corners=False)
    scores = logits.sigmoid() * presence.sigmoid()
    return boxes.clamp(0, 1), scores, full, m36


a = argparse.ArgumentParser()
a.add_argument("--imgsz", type=int, required=True)
a.add_argument("--fix", type=int, required=True)
a.add_argument("--n", type=int, default=200)
a.add_argument("--xattn", type=int, default=0)
a.add_argument("--coco", default=os.path.join(ROOT, "test", "data", "coco"))
a = a.parse_args()
fix.set_fix(bool(a.fix))
S = a.imgsz
model = Sam3Model.from_pretrained("facebook/sam3", token=os.environ.get("HF_TOKEN")).half().to("cuda").eval()
te, am = E.encode_concepts(model, Sam3Processor.from_pretrained("facebook/sam3", token=os.environ.get("HF_TOKEN")), CLASSES)
w = E.Sam3Wrapper(model, te, am, S).cuda().eval().half()
w.core.scale = w.core.scale.float()
core = w.core
core_text = (w.text_feat_all.unsqueeze(0), w.text_mask_all.unsqueeze(0))
imgs = images(a.n, a.coco)
z = zipfile.ZipFile(f"{a.coco}/val2017.zip")
rec = dict(image_id=[], box=[], score=[], cls=[], m36=[], full=[])
with torch.no_grad():
    for k, im in enumerate(imgs):
        bgr = cv2.imdecode(np.frombuffer(z.read("val2017/" + im["file_name"]), np.uint8), cv2.IMREAD_COLOR)
        x = torch.from_numpy((cv2.cvtColor(cv2.resize(bgr, (S, S)), cv2.COLOR_BGR2RGB).astype(np.float32) - 127.5) / 127.5).permute(2, 0, 1)[None].cuda().half()
        boxes, scores, full, m36 = forward(core, x)
        if k == 0 and a.xattn:
            det, mref = w(x)
            assert torch.equal(mref[0], m36.flatten(0, 1).view_as(mref[0])), "forward differs from Sam3Wrapper"
        b = boxes.float().cpu().numpy().reshape(-1, 4) * REF
        s = scores.float().cpu().numpy().reshape(-1)
        c = np.repeat(np.arange(len(CLASSES)), E.Q)
        idx = []
        for ci in range(len(CLASSES)):
            sel = np.where((c == ci) & (s >= 0.3))[0]
            idx += [sel[i] for i in nms(b[sel], s[sel])]
        if idx:
            it = torch.as_tensor(idx, device="cuda")
            f = full.flatten(0, 1)[it].float()
            f420 = F.interpolate(f[:, None], (REF, REF), mode="bilinear", align_corners=False)[:, 0] > 0.5
            rec["full"].append(np.packbits(f420.cpu().numpy().reshape(len(idx), -1), axis=1))
            rec["m36"].append(m36.flatten(0, 1)[it].cpu().numpy().astype(np.float16))
            rec["box"].append(b[idx]); rec["score"].append(s[idx]); rec["cls"].append(c[idx])
            rec["image_id"].append(np.full(len(idx), im["id"]))
        if k % 50 == 0: print(f"{k}/{len(imgs)} {len(idx)} dets", flush=True)
os.makedirs(OUT, exist_ok=True)
path = os.path.join(OUT, f"{S}_{'fix' if a.fix else 'stock'}{'_xattn' if a.xattn else ''}.npz")
np.savez_compressed(path, **{k: np.concatenate(v) for k, v in rec.items()}, full_hw=np.array(full.shape[-2:]))
print("saved", path, sum(len(v) for v in rec["score"]), "detections")
